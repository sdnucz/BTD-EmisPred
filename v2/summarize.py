"""Post-lock J80 reporting. Run with python -B summarize.py after the audit."""
import os
import sys
import json
import hashlib
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HOME = Path(__file__).resolve().parent
ALGS = ["XGB", "CAT", "LGBM", "RF", "GBR", "KNN", "KRR", "SVR"]
CONTEXTS = [f"fold{i:02d}" for i in range(1, 11)] + ["final"]
PROC = "八选一"
NAMES = ALGS + [PROC]
OOF, HOLD, EXT = "开发集折外", "留出集", "外部13"


def check(cond, message):
    if not cond:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=0, equal_nan=False)


def weighted(short, nir):
    return (20 * short + 80 * nir) / 100


def errors(y, p):
    e = p - y
    short = float(np.abs(e[y < 1000]).mean())
    nir = float(np.abs(e[y >= 1000]).mean())
    return [short, nir, weighted(short, nir)]


def stats(y, p):
    # A constant/singleton target has undefined R², even for perfect predictions.
    result = dict(n=len(y), R2=None, MAE=None, RMSE=None, bias=None, rho=None)
    if len(y):
        e = p - y
        result.update(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt(np.mean(e**2))),
                      bias=float(e.mean()))
        if len(y) > 1 and np.ptp(y) > 0:
            result["R2"] = float(1 - e @ e / np.sum((y - y.mean())**2))
            if np.ptp(p) > 0:
                result["rho"] = float(spearmanr(y, p)[0])
    return result


def bands(y):
    return {"全段": np.ones(len(y), dtype=bool), "<1000": y < 1000,
            "≥1000": y >= 1000, "1000–1099": (y >= 1000) & (y < 1100),
            "≥1100": y >= 1100}


def validate_trials(res, y, history, reviews, guards):
    ctx, alg = res["context"], res["algorithm"]
    chosen_source = res["source"]
    check(chosen_source in ("J80", "H"), (ctx, alg, "source"))
    passed = {}
    counts = {}
    for search, source, rows, review in (
        ("A", "H", res["a_trials"], res["a_review"]),
        ("J80", "J80", res["trials"], res["review"]),
    ):
        is_j = search == "J80"
        check([r["trial"] for r in rows] == list(range(100)), (ctx, alg, search, "trials"))
        short_list = []
        for r in rows:
            check(r["state"] in ("COMPLETE", "PRUNED"), (ctx, alg, r["trial"]))
            if r["state"] == "COMPLETE":
                a, b, rmse = r["short_MAE"], r["nir_MAE"], r["mean_RMSE"]
                check(np.isfinite([a, b, rmse]).all() and min(a, b, rmse) >= 0 and len(r["rmse"]) == 3,
                      (ctx, alg, search, r["trial"]))
                close(np.mean(r["rmse"]), rmse)
                close(weighted(a, b) if is_j else rmse, r["score"])
                check(r["feasible"] == (not is_j or rmse <= res["cap"]), "first-round constraint")
                if r["feasible"]:
                    short_list.append(r)
        counts[search] = sum(r["state"] == "COMPLETE" for r in rows)
        short_list.sort(key=lambda r: (r["score"], r["trial"]))
        top = [r["trial"] for r in short_list[:10]]
        check([r["trial"] for r in review] == top, (ctx, alg, search, "review list"))
        if not is_j:
            close(1.05 * short_list[0]["mean_RMSE"], res["cap"])
        else:
            n_first = len(short_list)
        selected = lambda trial: source == chosen_source and trial == res["best_trial"]
        for r in rows:
            history.append(dict(分区=ctx, 算法=alg, 搜索=search, 试验=r["trial"], 状态=r["state"],
                                首轮合格=r.get("feasible", False), 入围复核=r["trial"] in top,
                                入选=selected(r["trial"]), 短波MAE=r.get("short_MAE"),
                                二区MAE=r.get("nir_MAE"), 三折平均RMSE=r.get("mean_RMSE"),
                                首轮目标值=r.get("score"), 损失=r["loss_name"], 二区样本权重=r["weight"],
                                原因=r.get("reason"), 参数=json.dumps(r["params"], ensure_ascii=False)))
        valid = []
        for r in review:
            trial = r["trial"]
            keys = dict(分区=ctx, 算法=alg, 搜索=search, 试验=trial, 状态=r["state"],
                        入选=selected(trial), 原因=r.get("reason"))
            if r["state"] == "PRUNED":
                reviews.append(dict(**keys, 合格=False))
                continue
            check(r["state"] == "COMPLETE" and len(r["repeats"]) == 5, (ctx, alg, search, trial))
            repeats = r["repeats"]
            for k in ["short_MAE", "nir_MAE", "mean_RMSE", "rmse"]:
                close(repeats[0][k], rows[trial][k])
            objective = [rep["j80" if is_j else "mean_RMSE"] for rep in repeats]
            close([np.mean(objective), np.std(objective, ddof=1), np.mean([s["mean_RMSE"] for s in repeats])],
                  [r["score"], r["std"], r["mean_RMSE"]])
            check(r["feasible"] == (not is_j or r["mean_RMSE"] <= res["cap2"]), "review constraint")
            for i, rep in enumerate(repeats, 1):
                a, b = rep["short_MAE"], rep["nir_MAE"]
                r1, r2, r3 = rep["rmse"]
                close([weighted(a, b), np.mean([r1, r2, r3])], [rep["j80"], rep["mean_RMSE"]])
                reviews.append(dict(**keys, 轮次=i, 合格=r["feasible"], 短波MAE=a, 二区MAE=b,
                                    RMSE1=r1, RMSE2=r2, RMSE3=r3, 三折平均RMSE=rep["mean_RMSE"],
                                    J80=rep["j80"], 五轮目标均值=r["score"], 五轮目标标准差=r["std"],
                                    五轮平均RMSE=r["mean_RMSE"]))
            if r["feasible"]:
                valid.append(r)
        passed[source] = sorted(valid, key=lambda r: (r["score"], r["std"], r["trial"]))
    close(1.05 * passed["H"][0]["mean_RMSE"], res["cap2"])
    check(chosen_source == ("J80" if passed["J80"] else "H"), (ctx, alg, "fallback"))
    winner = passed[chosen_source][0]
    check(winner["trial"] == res["best_trial"], (ctx, alg, "winner"))
    best = res["trials" if chosen_source == "J80" else "a_trials"][winner["trial"]]
    guards.append(dict(分区=ctx, 算法=alg, 首轮RMSE上限=res["cap"], 首轮J80合格数=n_first,
                       基准复核数=len(res["a_review"]), 基准完成数=len(passed["H"]),
                       五轮RMSE上限=res["cap2"], J80复核数=len(res["review"]),
                       J80复核合格数=len(passed["J80"]), 实际来源=chosen_source,
                       回退=chosen_source == "H", 试验=best["trial"]))
    check(len(res["inner_prediction"]) == 5, (ctx, alg, "inner rounds"))
    for i, rep in enumerate(winner["repeats"]):
        ids = [part["valid"] for part in res["parts"][3*i:3*i+3]]
        target = y[np.concatenate(ids)]
        p = np.asarray(res["inner_prediction"][i], dtype=float)
        check(p.shape == target.shape and np.isfinite(p).all(), (ctx, alg, i, "inner predictions"))
        close(errors(target, p), [rep["short_MAE"], rep["nir_MAE"], rep["j80"]])
        pieces = np.split(p-target, np.cumsum(list(map(len, ids)))[:-1])
        close([np.sqrt(np.mean(err**2)) for err in pieces], rep["rmse"])
    scores = [rep["j80"] for rep in winner["repeats"]]
    close(np.mean(scores), res["score"])
    return best, counts, winner, float(np.std(scores, ddof=1))


def check_features(res, partition, repeats, columns, x, features):
    ctx, alg = res["context"], res["algorithm"]
    check(len(res["parts"]) == 16 and len(repeats) == 5 and all(len(r) == 3 for r in repeats),
          (ctx, alg, "part count"))
    refs = [part for group in repeats for part in group]
    for part, ref in zip(refs[:3], partition["inner"]):
        check(part["train"] == ref["fit_record_ids"] and part["valid"] == ref["valid_record_ids"],
              (ctx, alg, "frozen first round"))
    outer = partition["partition"]
    refs.append(dict(train=outer["fit_record_ids"], valid=[] if ctx == "final" else outer["valid_record_ids"]))
    for j, (p, ref) in enumerate(zip(res["parts"], refs)):
        check(p["ranker"] == alg and p["train"] == ref["train"] and p["valid"] == ref["valid"],
              (ctx, alg, j, "partition"))
        names = p["cols"]
        idx = columns.get_indexer(names)
        check(len(idx) == len(set(idx)) == 135 and idx.min() >= 0 and
              list(names[-5:]) == columns[-5:].tolist(), (ctx, alg, j, "columns"))
        med = np.asarray(p["medians"], dtype=float)
        check(med.shape == (135,) and np.isfinite(med).all(), (ctx, alg, j, "medians"))
        close(np.nanmedian(x[np.ix_(p["train"], idx)], axis=0), med)
        for k, (name, val) in enumerate(zip(names, med)):
            features.append(dict(分区=ctx, 算法=alg, 筛选器=p["ranker"],
                                 训练侧=f"第{j//3+1}轮内折{j%3+1}" if j < 15 else "重训",
                                 序号=k+1, 特征=name, 填补中位数=val))
    return idx, med


def evaluate_final(xh, xe, states):
    from models import predict
    xx = np.vstack([xh, xe])
    preds = {}
    for alg in ALGS:
        model = joblib.load(HOME / "results" / "final" / alg / "model.joblib")
        cols, med = states[alg]
        raw = xx[:, cols]
        z = np.where(np.isnan(raw), med, raw)
        check(np.isfinite(z).all(), (alg, "nonfinite features"))
        p = np.asarray(predict(model, alg, z), dtype=float)
        check(p.shape == (len(xx),) and np.isfinite(p).all(), (alg, "final predictions"))
        preds[alg] = p
        del model
    return pd.DataFrame(preds)


def main():
    # The upstream audit owns hash checks. Never read labels before both files exist.
    for file in ("lock.json", "audit.json"):
        check((HOME / file).is_file(), f"Missing {file}. Run the lock and audit first.")
    lock = read(HOME / "lock.json")
    check(hashlib.sha256((HOME / "audit.json").read_bytes()).hexdigest() == lock["audit_sha256"],
          "audit digest differs from frozen lock")
    audit = read(HOME / "audit.json")
    winners = lock["winners"]
    check(winners == audit["winners"] and ALGS == audit["tie_order"], "audit differs from frozen lock")
    check(set(winners) == set(CONTEXTS) and set(winners.values()) <= set(ALGS), "invalid winners")
    from features import matrix
    from frozen_partitions import load_frozen
    data = pd.read_csv(HOME / "split.csv", float_precision="round_trip")
    folds = data.fold.to_numpy()
    dev, hold = np.flatnonzero(folds >= 0), np.flatnonzero(folds == -1)
    y = data.y_nm.to_numpy(float)
    check((len(dev), len(hold), len(y)) == (817, 195, 1012) and np.isfinite(y).all(), "split")
    frozen = load_frozen(HOME / "Frozen_Partitions.json", HOME / "nir2_emission_dataset.csv",
                         data.SMILES.tolist(), dict(outer_folds=10, inner_folds=3))
    np.testing.assert_array_equal(hold, frozen["holdout"]["valid_record_ids"])
    columns = pd.Index(read(HOME / "columns.json"))
    with np.load(HOME / "data.npz") as raw:
        x = np.column_stack([raw["X"], raw["cf"]])
    check(x.shape == (1012, 2545) and len(columns) == 2545 and columns.is_unique, "feature matrix")
    repeated = read(HOME / "repeated.json")
    params, features, history, states, choices = [], [], [], {}, []
    reviews, guards = [], []
    oof = pd.DataFrame(index=dev, columns=NAMES, dtype=float)
    for i, ctx in enumerate(CONTEXTS):
        part = frozen["contexts"][(frozen["outer_order"] + ["final"])[i]]
        ids = np.flatnonzero(folds == i)
        scores = {}
        for alg in ALGS:
            res = read(HOME / "results" / ctx / alg / "result.json")
            check((ctx, alg) == (res["context"], res["algorithm"]), (ctx, alg, "identity"))
            state = check_features(res, part, repeated[ctx], columns, x, features)
            best, completed, winner, score_std = validate_trials(res, y, history, reviews, guards)
            scores[alg] = res["score"]
            rounds = winner["repeats"]
            params.append(dict(分区=ctx, 算法=alg, 内层入选=alg == winners[ctx],
                               实际来源=res["source"], 试验=best["trial"], A成功次数=completed["A"],
                               J80成功次数=completed["J80"], 损失=best["loss_name"], 二区样本权重=best["weight"],
                               短波MAE=float(np.mean([r["short_MAE"] for r in rounds])),
                               二区MAE=float(np.mean([r["nir_MAE"] for r in rounds])),
                               J80=scores[alg], J80标准差=score_std, 五轮平均RMSE=winner["mean_RMSE"],
                               参数=json.dumps(best["params"], ensure_ascii=False)))
            check(res["parts"][-1]["valid"] == ids.tolist(), (ctx, alg, "outer ids"))
            p = np.asarray(res["predictions"], dtype=float)
            check(p.shape == ids.shape and np.isfinite(p).all(), (ctx, alg, "OOF"))
            if ctx == "final":
                states[alg] = state
            else:
                oof.loc[ids, alg] = p
        order = sorted(ALGS, key=scores.get)
        check(order[0] == winners[ctx], (ctx, "winner disagrees with audit"))
        choices.append(dict(分区=ctx, 入选算法=order[0], 内层J80=scores[order[0]], **scores))
        for row in params[-len(ALGS):]:
            row["内层排名"] = order.index(row["算法"]) + 1
        if ctx != "final":
            oof.loc[ids, PROC] = oof.loc[ids, winners[ctx]].to_numpy()
    check(np.isfinite(oof.to_numpy()).all(), "OOF coverage")
    ext = pd.read_csv(HOME / "external13.csv", float_precision="round_trip")
    xe, sm = matrix(ext[["SMILES", "Solvent"]])
    docs, own = ext.record_id.str.startswith("doc_"), ext.record_id.str.startswith("own3_")
    check(len(ext) == len(set(sm)) == 13 and set(sm).isdisjoint(data.SMILES)
          and (docs.sum(), own.sum()) == (10, 3) and np.isfinite(ext.y_nm).all(), "external panel")
    pred = evaluate_final(x[hold], xe, states)
    pred[PROC] = pred[winners["final"]]
    internal = data[["Molecule", "Solvent", "y_nm", "fold"]].copy()
    internal.insert(0, "行号从0开始", internal.index)
    internal["入选算法"] = [winners["final" if i == -1 else CONTEXTS[i]] for i in folds]
    internal[NAMES] = np.nan
    internal.loc[dev, NAMES] = oof.to_numpy()
    internal.loc[hold, NAMES] = pred.iloc[:len(hold)].to_numpy()
    external = ext[["record_id", "compound", "Solvent", "y_nm"]].copy()
    external["入选算法"] = winners["final"]
    external[NAMES] = pred.iloc[len(hold):].to_numpy()
    panels = {OOF: internal.loc[dev], HOLD: internal.loc[hold], EXT: external,
              "文献10": external.loc[docs], "自有3": external.loc[own]}
    metrics, ranks, byfold = [], [], []
    for panel, df in panels.items():
        t = df.y_nm.to_numpy(float)
        for alg in NAMES:
            p = df[alg].to_numpy(float)
            check(np.isfinite(p).all(), (alg, panel))
            row = dict(模型=alg, 类型="选模流程" if alg == PROC else "固定算法")
            for band, mask in bands(t).items():
                values = stats(t[mask], p[mask])
                metrics.append(dict(样本集=panel, 模型=alg, 波段=band, **values))
                if panel == OOF:
                    for k in ["MAE", "RMSE", "R2"]:
                        row[band+k] = values[k]
            if panel == OOF:
                row["折外J80"] = errors(t, p)[2]
                row["外折入选次数"] = sum(winners[c] == alg for c in CONTEXTS[:-1]) if alg != PROC else None
                ranks.append(row)
                for i, ctx in enumerate(CONTEXTS[:-1]):
                    for band, mask in bands(t).items():
                        idx = mask & (folds[dev] == i)
                        byfold.append(dict(分区=ctx, 模型=alg, 波段=band, **stats(t[idx], p[idx])))
    # Descriptive ranking only, never used for any selection or refit.
    ranks.sort(key=lambda r: (r["折外J80"], NAMES.index(r["模型"])))
    for j, row in enumerate(ranks, 1):
        row["折外J80排名"] = j
    tables = {"开发集817条折外预测": panels[OOF], "留出195条预测": panels[HOLD],
              "外部13逐分子预测": external, "各波段指标": metrics, "各折指标": byfold,
              "内层选模": choices, "各折和最终参数": params, "各分区特征": features,
              "折外排名": ranks, "全部试验": history, "五轮复核明细": reviews, "约束核验": guards}
    out = HOME / "report"
    out.mkdir(exist_ok=True)
    for name, table in tables.items():
        pd.DataFrame(table).to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    result = dict(winners=winners, final_algorithm=winners["final"], algorithms=ALGS,
                  selection="每轮合并三折预测，按实测 1000 nm 分界。J80 等于短波 MAE × 20% 加二区 MAE × 80%。首轮与五轮平均全段 RMSE 上限分别为 A、H 的 105%。各算法按五轮平均 J80 比较。",
                  ranking="开发集十折合并 J80，仅描述，留出与外部样本未参与本轮选模",
                  counts={k:len(v) for k,v in tables.items()}, choices=choices, ranking_oof=ranks,
                  metrics=metrics, final_parameters=params[-len(ALGS):])
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                               allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(winners=winners, counts=result["counts"]), ensure_ascii=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
