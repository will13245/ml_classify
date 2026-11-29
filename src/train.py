"""训练入口：两模型交叉验证比较 → 锁定模型 → 一次最终测试 → 保存模型与元数据。

运行方式：python -m src.train
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone

import joblib
import sklearn
from sklearn.model_selection import StratifiedKFold

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    META_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PRIMARY_METRIC,
    RANDOM_STATE,
    TESTS_ARTIFACTS_DIR,
)
from src.data import make_split
from src.evaluate import (
    compare_models,
    compute_metrics,
    save_confusion_matrix,
    threshold_table,
)
from src.pipeline import build_candidates
from src.schema import FEATURES, LABELS


def _git_commit() -> str:
    """取当前提交短哈希，用于模型元数据追溯。"""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    X_train, X_test, y_train, y_test = make_split()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidates()

    print(f"== 两模型同协议交叉验证（{CV_FOLDS} 折，{PRIMARY_METRIC}）==")
    rows = compare_models(candidates, X_train, y_train, cv, PRIMARY_METRIC)
    for row in rows:
        print(
            f"  {row['name']:<20} mean={row['mean']:.4f} "
            f"std={row['std']:.4f} ({row['cv_seconds']}s)"
        )

    best_row = max(rows, key=lambda item: item["mean"])
    best_name = best_row["name"]
    best_pipeline = candidates[best_name]
    print(f"\n选定模型：{best_name}（CV {PRIMARY_METRIC} = {best_row['mean']:.4f}）")

    started = time.perf_counter()
    best_pipeline.fit(X_train, y_train)
    fit_seconds = round(time.perf_counter() - started, 3)

    # 最终测试集只评价这一次，之后不再据其调参。
    y_pred = best_pipeline.predict(X_test[FEATURES])
    test_metrics = compute_metrics(y_test, y_pred)
    print("最终测试集（仅评价一次）：")
    for key, value in test_metrics.items():
        print(f"  {key:<16} {value:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    size_kb = round(MODEL_PATH.stat().st_size / 1024, 1)

    meta = {
        "model_name": best_name,
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "labels": LABELS,
        "feature_ranges": {
            "min": {name: float(X_train[name].min()) for name in FEATURES},
            "max": {name: float(X_train[name].max()) for name in FEATURES},
        },
        "primary_metric": PRIMARY_METRIC,
        "cv_results": rows,
        "test_metrics": test_metrics,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "fit_seconds": fit_seconds,
        "model_size_kb": size_kb,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "sha256": sha256,
    }
    META_PATH.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    TESTS_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (TESTS_ARTIFACTS_DIR / "model_comparison.json").write_text(
        json.dumps(
            {"cv": rows, "test": test_metrics, "selected": best_name},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    evidence = threshold_table(best_pipeline, X_test, y_test, thresholds=(0.3, 0.5, 0.7))
    (TESTS_ARTIFACTS_DIR / "threshold_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n自主功能证据（阈值↑ → 覆盖率↓）：")
    for row in evidence:
        print(
            f"  threshold={row['threshold']:.1f} "
            f"coverage={row['coverage']:.3f} "
            f"covered_acc={row['covered_accuracy']:.4f}"
        )

    save_confusion_matrix(
        y_test, y_pred, FIGURES_DIR / "confusion_matrix.png", labels=LABELS
    )
    print(f"\n已保存模型：{MODEL_PATH}（{size_kb} KB）")
    print(f"已保存元数据：{META_PATH}")
    print(f"已保存混淆矩阵：{FIGURES_DIR / 'confusion_matrix.png'}")
    print(f"模型 SHA256：{sha256}")


if __name__ == "__main__":
    main()
