"""7일간 매 정각의 예측을 수정 불가능한 시간별 CSV로 보관한다.

실측 수집과 독립적으로 실패할 수 있으며, 모델/학습 설정은 변경하지 않는다.
--check-only는 과거 관측으로 모델 로딩/예측만 점검하며 절대 파일을 쓰지 않는다.
"""
import argparse
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
KST = ZoneInfo("Asia/Seoul")
START = datetime(2026, 12, 21)
END = datetime(2026, 12, 28)  # 12/27 23:00까지
MODEL_VERSION = "20261118-0048"

def now_kst():
    return datetime.now(KST).replace(tzinfo=None)


def in_window(base):
    return START <= base < END and base.minute == base.second == base.microsecond == 0


def destination(base):
    return ROOT / "data" / "predictions" / base.strftime("%Y-%m-%d") / base.strftime("%H00.csv")


def read_recent(base, cutoff, data_dir):
    """기준 시각 이후의 관측은 사용하지 않는다. 수집 시각 원본도 보존한다."""
    import pandas as pd

    files = [data_dir / "live" / f"{d:%Y-%m-%d}.csv"
             for d in (base - timedelta(days=1), base)]
    frames = [pd.read_csv(f, dtype={"PKLT_CD": str}) for f in files if f.exists()]
    if not frames:
        raise RuntimeError("최근 실측 CSV 없음")
    live = pd.concat(frames, ignore_index=True)
    live["collected_at"] = pd.to_datetime(live["collected_at"], errors="coerce")
    live = live[(live.collected_at >= base - timedelta(hours=3))
                & (live.collected_at <= cutoff)
                & (live.collected_at < base + timedelta(minutes=5))].copy()
    live["cnt"] = pd.to_numeric(live.NOW_PRK_VHCL_CNT, errors="coerce")
    live["cap"] = pd.to_numeric(live.TPKCT, errors="coerce")
    live = live[(pd.to_numeric(live.PRK_STTS_YN, errors="coerce") == 1)
                & (live.cnt >= 0) & (live.cap > 0)].copy()
    live["t"] = live.collected_at.dt.floor("5min")
    return (live.sort_values("collected_at")
            .drop_duplicates(["PKLT_CD", "t"], keep="last"))


def forecast(predictor, recent, base):
    """운영 Predictor와 동일한 모델/평소 패턴을 사용하고 각 예측을 구분한다."""
    import numpy as np
    import pandas as pd

    recent = recent[recent.PKLT_CD.isin(predictor.lots)].copy()
    current = recent[recent.t == base]
    if current.empty:
        raise RuntimeError("정각에 해당하는 유효한 실측값 없음")
    occ, cap, actual_base = predictor._grid(recent[["t", "PKLT_CD", "cnt", "cap"]], now=base)
    if actual_base != base:
        raise RuntimeError("예측 기준 시각 불일치")
    pred = predictor._predict_steps(occ, cap, actual_base, list(range(1, 37)))
    pred = pred.dropna(subset=["cap", "pred"]).copy()
    pred = pred[(pred.cap > 0) & pred.pred.between(0, 1)]
    if pred.empty or set(pred.h) != set(range(1, 37)):
        raise RuntimeError("5~180분 예측 일부 또는 전체 누락")
    if pred.duplicated(["PKLT_CD", "h"]).any():
        raise RuntimeError("주차장/예측거리 중복")

    latest = recent.sort_values("collected_at").drop_duplicates("PKLT_CD", keep="last").set_index("PKLT_CD")
    pred["base_time"] = base
    pred["arrival"] = base + pd.to_timedelta(pred.h * 5, unit="min")
    pred["horizon_min"] = pred.h * 5
    pred["model_version"] = MODEL_VERSION
    pred["PKLT_NM"] = pred.PKLT_CD.map(predictor.a["lot_master"].PKLT_NM)
    pred["last_observed_at"] = pred.PKLT_CD.map(latest.collected_at)
    pred["source_updated_at"] = pred.PKLT_CD.map(latest.NOW_PRK_VHCL_UPDT_TM)
    pred["observed_this_hour"] = pred.PKLT_CD.isin(current.PKLT_CD)
    pred["now_free"] = pred.cap - (pred.cap * pred.occ).round()
    pred["pred_free_raw"] = pred.cap * (1 - pred.pred)
    # 서비스 Predictor.predict와 같은 반올림 규칙
    pred["pred_free"] = pred.cap - (pred.cap * pred.pred).round()
    # 2시간 초과 확률은 검증되지 않았으므로 저장하지 않음
    pred["prob_free_ge_k"] = np.where(pred.h <= predictor.max_h, pred.prob, np.nan)
    pred["free_threshold"] = predictor.k
    return pred[["base_time", "arrival", "horizon_min", "PKLT_CD", "PKLT_NM",
                 "model_version", "method", "cap", "now_free", "pred_free", "pred_free_raw",
                 "prob_free_ge_k", "free_threshold", "last_observed_at",
                 "source_updated_at", "observed_this_hour"]].sort_values(["horizon_min", "PKLT_CD"])


def write_once(frame, path, temp_dir=None):
    """한 시간의 예측 파일은 최초 기록만 보존한다. 중복 실행/덮어쓰기 금지."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=temp_dir or path.parent, prefix=".forecast-", suffix=".tmp", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8")
        try:
            os.link(tmp, path)  # 동일 파일시스템의 원자적인, 기존 파일 비덮어쓰기 생성
        except FileExistsError:
            print(f"이미 저장됨: {path}")
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


def latest_check_base():
    import pandas as pd
    files = sorted((ROOT / "data" / "live").glob("*.csv"))[-2:]
    for f in reversed(files):
        t = pd.to_datetime(pd.read_csv(f, usecols=["collected_at"]).collected_at, errors="coerce")
        t = t[t.dt.minute < 5]
        if not t.empty:
            return t.max().floor("h").to_pydatetime()
    raise RuntimeError("점검용 정각 관측값 없음")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduled-hour", help="KST YYYY-MM-DD HH:00")
    parser.add_argument("--check-only", action="store_true", help="과거 자료로 점검만 수행, 저장 안 함")
    args = parser.parse_args()
    if not args.check_only and not args.scheduled_hour:
        parser.error("--scheduled-hour가 필요합니다")
    base = (datetime.strptime(args.scheduled_hour, "%Y-%m-%d %H:%M")
            if args.scheduled_hour else latest_check_base())
    if not args.check_only:
        if not in_window(base):
            print("실험 기간 또는 정각 아님: 예측 저장 생략")
            return 0
        if destination(base).exists():
            print("이미 저장된 시간: 예측 저장 생략")
            return 0
        if not base <= now_kst() < base + timedelta(minutes=5):
            raise RuntimeError("정각 이후 5분을 넘겼거나 미래 기준 시각: 소급 예측 저장 금지")

    sys.path.insert(0, str(ROOT / "ml"))
    from jariml import Predictor

    p = Predictor.load(models_dir=ROOT / "ml" / "models", version=MODEL_VERSION)
    cutoff = base + timedelta(minutes=5) - timedelta(microseconds=1) if args.check_only else now_kst()
    recent = read_recent(base, cutoff, ROOT / "data")
    frame = forecast(p, recent, base)
    issued_at = now_kst()
    frame.insert(0, "issued_at", issued_at)
    print(f"기준={base} / 모델={MODEL_VERSION} / {frame.PKLT_CD.nunique()}개 주차장 / {len(frame)}행")
    if args.check_only:
        print("점검 완료: 원격/로컬 실측 및 예측 파일 변경 없음")
        return 0
    if not base <= issued_at < base + timedelta(minutes=5):
        raise RuntimeError("첫 예측 대상 시각이 이미 지나갔음: 저장 금지")
    write_once(frame, destination(base), temp_dir=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
