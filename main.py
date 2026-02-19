import random
import json
import csv
import shutil
import textwrap
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.optim as optim
import gymnasium as gym
import matplotlib.pyplot as plt
from models import MLPPolicy, MLPValue

EXPERIMENT_LABELS = {
    "vpg_ref": "Vanilla Policy Gradient (без энтропии)",
    "baseline_running_mean": "PG + baseline: running mean return",
    "baseline_value": "PG + baseline: value function",
    "baseline_rloo": "PG + baseline: RLOO",
    "entropy_decay_value": "Value baseline + энтропия: линейный спад",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_jsonable(x):
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_jsonable(v) for v in x]
    if isinstance(x, tuple):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def to_cpu_state_dict(state_dict):
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def discounted_returns(rewards, gamma, normalize=False):
    out = []
    g = 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    out.reverse()
    t = torch.tensor(out, dtype=torch.float32)
    if normalize and t.numel() > 1:
        t = (t - t.mean()) / (t.std() + 1e-8)
    return t


def get_beta(config, episode):
    ent = config.get("entropy", {"mode": "none"})
    mode = ent.get("mode", "none")
    if mode == "none":
        return 0.0
    if mode == "fixed":
        return float(ent.get("beta", 0.0))
    if mode == "linear":
        start = float(ent.get("start", 0.0))
        end = float(ent.get("end", 0.0))
        total = max(1, int(config["episodes"]) - 1)
        t = (episode - 1) / total
        return float(start + (end - start) * t)
    return 0.0


def run_episode(env, model, config, train_mode, return_obs=False):
    obs, _ = env.reset()
    done = False
    truncated = False
    rewards = []
    log_probs = []
    entropies = []
    obs_list = []
    total_reward = 0.0

    while not done and not truncated:
        if return_obs:
            obs_list.append(obs)
        x = torch.tensor(obs, dtype=torch.float32, device=config["device"]).unsqueeze(0)
        logits = model(x)
        dist = torch.distributions.Categorical(logits=logits)
        if train_mode:
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            a = int(action.item())
        else:
            a = int(torch.argmax(logits, dim=-1).item())
        obs, reward, done, truncated, _ = env.step(a)
        rewards.append(reward)
        total_reward += reward

    if return_obs:
        obs_t = torch.tensor(np.asarray(obs_list), dtype=torch.float32, device=config["device"])
    else:
        obs_t = None

    return log_probs, entropies, rewards, total_reward, obs_t


def eval_loop(env, model, config):
    rs = []
    model.eval()
    with torch.no_grad():
        for _ in range(config["eval_episodes"]):
            _, _, _, r, _ = run_episode(env, model, config, train_mode=False)
            rs.append(r)
    return float(np.mean(rs))


def get_lr(config, episode):
    sched = config.get("lr_schedule", {"mode": "none"})
    mode = sched.get("mode", "none")
    if mode == "none":
        return float(config["lr"])
    if mode == "linear":
        start = float(sched.get("start", config["lr"]))
        end = float(sched.get("end", config["lr"]))
        total = max(1, int(config["episodes"]) - 1)
        t = (episode - 1) / total
        return float(start + (end - start) * t)
    return float(config["lr"])


def baseline_mode(config):
    b = config.get("baseline", {"mode": "none"})
    return str(b.get("mode", "none"))


def normalize_advantages(adv, eps=1e-8):
    if adv.numel() <= 1:
        return adv
    return (adv - adv.mean()) / (adv.std() + eps)


def rloo_baselines(episode_returns0):
    # episode_returns0: 1D tensor [K]
    k = int(episode_returns0.numel())
    if k <= 1:
        return torch.zeros_like(episode_returns0)
    total = episode_returns0.sum()
    return (total - episode_returns0) / float(k - 1)


def clip_grad(params, max_norm):
    if max_norm is None:
        return
    if float(max_norm) <= 0:
        return
    torch.nn.utils.clip_grad_norm_(params, float(max_norm))


def make_run_dir(config):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(config["save_dir"]) / f"{config['run_name']}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def train(config):
    set_seed(config["seed"])
    train_env = gym.make(config["env_id"])
    eval_env = gym.make(config["env_id"])
    train_env.action_space.seed(config["seed"])
    eval_env.action_space.seed(config["seed"])
    train_env.reset(seed=config["seed"])
    eval_env.reset(seed=config["seed"] + 1)

    cfg = dict(config)
    cfg["device"] = str(cfg["device"])
    cfg["obs_dim"] = train_env.observation_space.shape[0]
    cfg["act_dim"] = train_env.action_space.n
    model_cfg = dict(cfg["model"])
    model_cfg["obs_dim"] = cfg["obs_dim"]
    model_cfg["act_dim"] = cfg["act_dim"]

    device = torch.device(cfg["device"])
    model = MLPPolicy(model_cfg).to(device)
    opt = optim.Adam(model.parameters(), lr=get_lr(cfg, 1))

    bmode = baseline_mode(cfg)
    value_model = None
    value_opt = None
    if bmode == "value":
        vcfg = dict(cfg.get("value_model", {}))
        vcfg.setdefault("hidden_sizes", model_cfg["hidden_sizes"])
        vcfg["obs_dim"] = cfg["obs_dim"]
        value_model = MLPValue(vcfg).to(device)
        value_opt = optim.Adam(value_model.parameters(), lr=float(cfg.get("value_lr", cfg["lr"])))

    rewards = []
    metrics = []
    best_eval_avg = float("-inf")
    best_state_dict = to_cpu_state_dict(model.state_dict())
    best_value_state_dict = to_cpu_state_dict(value_model.state_dict()) if value_model is not None else None

    update_batch_episodes = int(cfg.get("update_batch_episodes", 1))
    update_batch_episodes = max(1, update_batch_episodes)
    adv_norm = bool(cfg.get("advantage_normalize", True))
    value_coef = float(cfg.get("value_coef", 1.0))
    clip_grad_norm = cfg.get("clip_grad_norm", None)

    running_mean_baseline = 0.0
    baseline_alpha = float(cfg.get("baseline_alpha", 0.05))
    baseline_alpha = min(max(baseline_alpha, 0.0), 1.0)
    baseline_warmup = int(cfg.get("baseline_warmup_episodes", 0))

    batch = []

    for ep in range(1, cfg["episodes"] + 1):
        model.train()
        beta = get_beta(cfg, ep)

        # keep optimizer lr consistent with schedule (episode-based)
        lr_now = get_lr(cfg, ep)
        for g in opt.param_groups:
            g["lr"] = lr_now

        if value_opt is not None:
            for g in value_opt.param_groups:
                g["lr"] = float(cfg.get("value_lr", lr_now))

        b_scalar = float(running_mean_baseline)
        log_probs, entropies, r_list, ep_reward, obs_t = run_episode(
            train_env, model, cfg, train_mode=True, return_obs=(value_model is not None)
        )
        returns = discounted_returns(r_list, cfg["gamma"], normalize=False).to(device)

        # update running mean baseline using episode discounted return (G0)
        ep_ret0 = float(returns[0].detach().cpu().item()) if returns.numel() else 0.0
        if ep > baseline_warmup:
            running_mean_baseline = (1.0 - baseline_alpha) * running_mean_baseline + baseline_alpha * ep_ret0

        batch.append({
            "log_probs": torch.cat(log_probs),
            "entropies": torch.cat(entropies),
            "returns": returns,
            "obs": obs_t,
            "baseline_scalar": b_scalar,
            "returns0": returns[0].detach(),
        })

        if (len(batch) >= update_batch_episodes) or (ep == cfg["episodes"]):
            all_log_probs = torch.cat([b["log_probs"] for b in batch], dim=0)
            all_ent = torch.cat([b["entropies"] for b in batch], dim=0)
            all_returns = torch.cat([b["returns"] for b in batch], dim=0)

            if bmode == "none":
                adv = all_returns
                value_loss = None
            elif bmode == "running_mean":
                adv = torch.cat([b["returns"] - float(b["baseline_scalar"]) for b in batch], dim=0)
                value_loss = None
            elif bmode == "rloo":
                rets0 = torch.stack([b["returns0"] for b in batch], dim=0).to(device)
                baselines0 = rloo_baselines(rets0)
                adv = torch.cat([b["returns"] - baselines0[i] for i, b in enumerate(batch)], dim=0)
                value_loss = None
            elif bmode == "value":
                obs_cat = torch.cat([b["obs"] for b in batch if b["obs"] is not None], dim=0)
                values = value_model(obs_cat).squeeze(-1)
                adv = all_returns - values.detach()
                value_loss = torch.mean((values - all_returns) ** 2)
            else:
                adv = all_returns
                value_loss = None

            if adv_norm:
                adv = normalize_advantages(adv)

            loss_pg = -(all_log_probs * adv).mean()
            ent_term = all_ent.mean()
            loss = loss_pg - float(beta) * ent_term
            if value_loss is not None:
                loss = loss + value_coef * value_loss

            opt.zero_grad()
            if value_opt is not None:
                value_opt.zero_grad()
            loss.backward()
            clip_grad(model.parameters(), clip_grad_norm)
            if value_model is not None:
                clip_grad(value_model.parameters(), clip_grad_norm)
            opt.step()
            if value_opt is not None:
                value_opt.step()
            batch = []

        rewards.append(ep_reward)

        if ep % cfg["log_every"] == 0:
            train_avg = float(np.mean(rewards[-cfg["log_every"]:]))
            eval_avg = eval_loop(eval_env, model, cfg)
            if eval_avg > best_eval_avg:
                best_eval_avg = eval_avg
                best_state_dict = to_cpu_state_dict(model.state_dict())
                if value_model is not None:
                    best_value_state_dict = to_cpu_state_dict(value_model.state_dict())
            row = {
                "episode": ep,
                "train_avg": train_avg,
                "eval_avg": eval_avg,
                "beta": float(beta),
            }
            metrics.append(row)
            print(f"run={cfg['run_name']} episode={ep} train_avg={train_avg:.2f} eval_avg={eval_avg:.2f} beta={beta:.6f}")

    run_dir = make_run_dir(cfg)

    threshold = cfg["solve_threshold"]
    convergence_episode = None
    for m in metrics:
        if m["eval_avg"] >= threshold:
            convergence_episode = int(m["episode"])
            break

    summary = {
        "experiment_name": cfg["experiment_name"],
        "method": cfg["method"],
        "run_name": cfg["run_name"],
        "seed": int(cfg["seed"]),
        "total_episodes": int(cfg["episodes"]),
        "solve_threshold": float(threshold),
        "convergence_episode": convergence_episode,
        "best_eval_avg": float(max([m["eval_avg"] for m in metrics])) if metrics else 0.0,
        "last_eval_avg": float(metrics[-1]["eval_avg"]) if metrics else 0.0,
        "best_train_avg": float(max([m["train_avg"] for m in metrics])) if metrics else 0.0,
        "last_train_avg": float(metrics[-1]["train_avg"]) if metrics else 0.0,
    }

    with (run_dir / "config.json").open("w") as f:
        json.dump(to_jsonable(cfg), f, indent=2)
    with (run_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    with (run_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    torch.save(to_cpu_state_dict(model.state_dict()), run_dir / "model.pt")
    torch.save(to_cpu_state_dict(best_state_dict), run_dir / "best_model.pt")
    if value_model is not None:
        torch.save(to_cpu_state_dict(value_model.state_dict()), run_dir / "value_model.pt")
        torch.save(to_cpu_state_dict(best_value_state_dict), run_dir / "best_value_model.pt")

    print(f"saved={run_dir}")

    train_env.close()
    eval_env.close()

    return {
        "experiment_name": cfg["experiment_name"],
        "method": cfg["method"],
        "seed": int(cfg["seed"]),
        "run_name": cfg["run_name"],
        "run_dir": str(run_dir),
        "summary": summary,
        "metrics": metrics,
    }


def safe_mean(xs):
    return float(np.mean(xs)) if xs else None


def safe_std(xs):
    return float(np.std(xs)) if xs else None


def plot_seed_compare(report_dir, results):
    plt.figure(figsize=(8, 4.5))
    for r in results:
        x = [m["episode"] for m in r["metrics"]]
        y = [m["eval_avg"] for m in r["metrics"]]
        plt.plot(x, y, label=f"seed={r['seed']}")
    plt.xlabel("episode")
    plt.ylabel("eval_avg")
    plt.legend()
    plt.tight_layout()
    plt.savefig(report_dir, dpi=140)
    plt.close()


def build_experiment_report(base_config, experiment_name, results):
    finals = [r["summary"]["last_eval_avg"] for r in results]
    bests = [r["summary"]["best_eval_avg"] for r in results]
    convs = [r["summary"]["convergence_episode"] for r in results if r["summary"]["convergence_episode"] is not None]

    report = {
        "experiment_name": experiment_name,
        "display_name": results[0].get("display_name", EXPERIMENT_LABELS.get(experiment_name, experiment_name)) if results else experiment_name,
        "method": results[0]["method"] if results else "",
        "n_seeds": len(results),
        "seeds": [int(r["seed"]) for r in results],
        "solve_threshold": float(base_config["solve_threshold"]),
        "solved_rate": float(len(convs) / len(results)) if results else 0.0,
        "speed_convergence_episode_mean": safe_mean(convs),
        "speed_convergence_episode_std": safe_std(convs),
        "final_reward_mean": safe_mean(finals),
        "final_reward_std": safe_std(finals),
        "best_reward_mean": safe_mean(bests),
        "best_reward_std": safe_std(bests),
        "runs": [
            {
                "seed": int(r["seed"]),
                "run_name": r["run_name"],
                "run_dir": r["run_dir"],
                "summary": r["summary"],
            }
            for r in results
        ],
    }

    with Path(f"reference_summary_{experiment_name}.json").open("w") as f:
        json.dump(report, f, indent=2)
    plot_seed_compare(Path(f"eval_curves_by_seed_{experiment_name}.png"), results)

    return report


def build_global_rl_report(base_config, reports):
    rows = []
    for r in reports:
        rows.append({
            "experiment_name": r["experiment_name"],
            "display_name": r.get("display_name", EXPERIMENT_LABELS.get(r["experiment_name"], r["experiment_name"])),
            "method": r["method"],
            "n_seeds": r["n_seeds"],
            "best_reward_mean": r["best_reward_mean"],
            "best_reward_std": r["best_reward_std"],
            "final_reward_mean": r["final_reward_mean"],
            "final_reward_std": r["final_reward_std"],
            "convergence_episode_mean": r["speed_convergence_episode_mean"],
            "convergence_episode_std": r["speed_convergence_episode_std"],
            "solved_rate": r["solved_rate"],
        })

    rows.sort(key=lambda x: x["experiment_name"])

    with Path("rl_table.json").open("w") as f:
        json.dump(rows, f, indent=2)

    with Path("rl_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "Эксперимент",
                "Метод",
                "Сидов",
                "Лучшая награда (ср)",
                "Лучшая награда (std)",
                "Финальная награда (ср)",
                "Финальная награда (std)",
                "Эпизод до порога (ср)",
                "Эпизод до порога (std)",
                "Доля успешных запусков",
            ],
        )
        w.writeheader()
        for row in rows:
            w.writerow({
                "Эксперимент": row["display_name"],
                "Метод": row["method"],
                "Сидов": row["n_seeds"],
                "Лучшая награда (ср)": row["best_reward_mean"],
                "Лучшая награда (std)": row["best_reward_std"],
                "Финальная награда (ср)": row["final_reward_mean"],
                "Финальная награда (std)": row["final_reward_std"],
                "Эпизод до порога (ср)": row["convergence_episode_mean"],
                "Эпизод до порога (std)": row["convergence_episode_std"],
                "Доля успешных запусков": row["solved_rate"],
            })

    lines = []
    lines.append("# RL Experiments")
    lines.append("")
    lines.append("| Эксперимент | Метод | Сидов | Лучшая награда (ср) | Лучшая награда (std) | Финальная награда (ср) | Финальная награда (std) | Эпизод до порога (ср) | Эпизод до порога (std) | Доля успешных |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        conv_mean = f"{row['convergence_episode_mean']:.2f}" if row["convergence_episode_mean"] is not None else "-"
        conv_std = f"{row['convergence_episode_std']:.2f}" if row["convergence_episode_std"] is not None else "-"
        lines.append(
            f"| {row['display_name']} | {row['method']} | {row['n_seeds']} | {row['best_reward_mean']:.2f} | {row['best_reward_std']:.2f} | {row['final_reward_mean']:.2f} | {row['final_reward_std']:.2f} | {conv_mean} | {conv_std} | {row['solved_rate']:.2f} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("- VPG: простой, но шумный.")
    lines.append("- Baseline: ниже variance, обычно стабильнее.")
    lines.append("- Value baseline: лучше sample efficiency, но сложнее и может вносить bias при плохом value.")
    lines.append("- RLOO: компромисс по variance/простоте.")
    lines.append("- Entropy: лучше exploration, но может тормозить выход на максимум.")

    Path("rl_report.md").write_text("\n".join(lines))

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(16, 9))
        ax.axis("off")
        title = "CartPole: сравнение policy gradient подходов"
        ax.text(0.5, 0.96, title, ha="center", va="top", fontsize=20, fontweight="bold")

        table_cols = [
            "Эксперимент",
            "Метод",
            "Сидов",
            "Лучш. награда (ср)",
            "Лучш. награда (std)",
            "Фин. награда (ср)",
            "Фин. награда (std)",
            "Эпизод до порога (ср)",
            "Эпизод до порога (std)",
            "Доля успеха",
        ]
        table_data = []
        for row in rows:
            table_data.append([
                row["display_name"],
                row["method"],
                row["n_seeds"],
                f"{row['best_reward_mean']:.2f}" if row["best_reward_mean"] is not None else "-",
                f"{row['best_reward_std']:.2f}" if row["best_reward_std"] is not None else "-",
                f"{row['final_reward_mean']:.2f}" if row["final_reward_mean"] is not None else "-",
                f"{row['final_reward_std']:.2f}" if row["final_reward_std"] is not None else "-",
                f"{row['convergence_episode_mean']:.2f}" if row["convergence_episode_mean"] is not None else "-",
                f"{row['convergence_episode_std']:.2f}" if row["convergence_episode_std"] is not None else "-",
                f"{row['solved_rate']:.2f}",
            ])

        table = ax.table(
            cellText=table_data,
            colLabels=table_cols,
            loc="upper center",
            cellLoc="center",
            bbox=[0.02, 0.40, 0.96, 0.48],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)

        notes_title = "Краткий анализ подходов"
        notes_text = [
            "VPG: простой, но шумный.",
            "Baseline: ниже variance, обычно стабильнее.",
            "Value baseline: лучше sample efficiency, но сложнее и может вносить bias при плохом value.",
            "RLOO: компромисс по variance/простоте.",
            "Entropy: лучше exploration, но может тормозить выход на максимум.",
        ]
        wrapped = "\n".join([textwrap.fill(f"- {x}", 130) for x in notes_text])
        ax.text(0.02, 0.34, notes_title, ha="left", va="top", fontsize=14, fontweight="bold")
        ax.text(0.02, 0.32, wrapped, ha="left", va="top", fontsize=12)

        fig.tight_layout()
        fig.savefig("rl_report_one_slide.pdf", dpi=200)
        plt.close(fig)
    except Exception:
        pass

    print("global_report_saved=./rl_report_one_slide.pdf")


def expand_seed_runs(base_config, run_templates):
    out = []
    for t in run_templates:
        for seed in t["seeds"]:
            cfg = dict(base_config)
            cfg.update({
                "experiment_name": t["experiment_name"],
                "display_name": t["display_name"],
                "method": t["method"],
                "run_name": f"{t['run_name']}_seed{seed}",
                "seed": int(seed),
                "model": dict(t["model"]),
                "entropy": dict(t["entropy"]),
                "baseline": dict(t.get("baseline", {"mode": "none"})),
            })
            if "value_model" in t:
                cfg["value_model"] = dict(t["value_model"])
            if "value_lr" in t:
                cfg["value_lr"] = float(t["value_lr"])
            if "value_coef" in t:
                cfg["value_coef"] = float(t["value_coef"])
            out.append(cfg)
    return out


def run_parallel(run_configs, max_workers):
    if max_workers <= 1:
        return [(cfg, train(cfg)) for cfg in run_configs]
    out = []
    try:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_cfg = {executor.submit(train, cfg): cfg for cfg in run_configs}
            for future in as_completed(future_to_cfg):
                cfg = future_to_cfg[future]
                result = future.result()
                out.append((cfg, result))
    except PermissionError:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_cfg = {executor.submit(train, cfg): cfg for cfg in run_configs}
            for future in as_completed(future_to_cfg):
                cfg = future_to_cfg[future]
                result = future.result()
                out.append((cfg, result))
    out.sort(key=lambda x: x[0]["run_name"])
    return out


def collect_results_from_runs(save_dir):
    latest = {}
    base = Path(save_dir)
    if not base.exists():
        return []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        cfg_path = d / "config.json"
        summary_path = d / "summary.json"
        metrics_path = d / "metrics.json"
        if not (cfg_path.exists() and summary_path.exists() and metrics_path.exists()):
            continue
        cfg = json.loads(cfg_path.read_text())
        summary = json.loads(summary_path.read_text())
        metrics = json.loads(metrics_path.read_text())
        rec = {
            "experiment_name": cfg.get("experiment_name", ""),
            "display_name": cfg.get("display_name", EXPERIMENT_LABELS.get(cfg.get("experiment_name", ""), cfg.get("experiment_name", ""))),
            "method": cfg.get("method", ""),
            "seed": int(cfg.get("seed", 0)),
            "run_name": cfg.get("run_name", d.name),
            "run_dir": str(d),
            "summary": summary,
            "metrics": metrics,
        }
        key = rec["run_name"]
        mtime = d.stat().st_mtime
        if key not in latest or mtime > latest[key][0]:
            latest[key] = (mtime, rec)
    results = [x[1] for x in latest.values()]
    results.sort(key=lambda x: x["run_name"])
    return results


def clean_runs_dir(save_dir):
    p = Path(save_dir)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    base_config = {
        "env_id": "CartPole-v1",
        "episodes": 600,
        "gamma": 0.99,
        "lr": 7e-4,
        "lr_schedule": {"mode": "none"},
        "log_every": 25,
        "eval_episodes": 10,
        "solve_threshold": 475.0,
        "save_dir": "runs",
        "device": device,
        "max_workers": 10,
        "clean_runs": True,
        "save_video": True,
        "plot_curves_per_run": False,
        "update_batch_episodes": 4,
        "advantage_normalize": True,
        "clip_grad_norm": 1.0,
        "baseline": {"mode": "none"},
        "baseline_alpha": 0.05,
        "baseline_warmup_episodes": 10,
        "value_model": {"hidden_sizes": [64, 64]},
        "value_lr": 1e-3,
        "value_coef": 0.5,
    }

    run_templates = [
        {
            "experiment_name": "vpg_ref",
            "display_name": "Vanilla Policy Gradient (без энтропии)",
            "method": "VPG",
            "run_name": "vpg_mlp_64x64",
            "seeds": [42, 43, 44],
            "model": {"hidden_sizes": [64, 64]},
            "entropy": {"mode": "none"},
            "baseline": {"mode": "none"},
        },
        {
            "experiment_name": "baseline_running_mean",
            "display_name": "PG + baseline: running mean return",
            "method": "Baseline-mean",
            "run_name": "pg_mean_baseline_mlp_64x64",
            "seeds": [42, 43, 44],
            "model": {"hidden_sizes": [64, 64]},
            "entropy": {"mode": "none"},
            "baseline": {"mode": "running_mean"},
        },
        {
            "experiment_name": "baseline_value",
            "display_name": "PG + baseline: value function",
            "method": "Baseline-value",
            "run_name": "pg_value_baseline_mlp_64x64",
            "seeds": [42, 43, 44],
            "model": {"hidden_sizes": [64, 64]},
            "entropy": {"mode": "none"},
            "baseline": {"mode": "value"},
        },
        {
            "experiment_name": "baseline_rloo",
            "display_name": "PG + baseline: RLOO",
            "method": "Baseline-RLOO",
            "run_name": "pg_rloo_baseline_mlp_64x64",
            "seeds": [42, 43, 44],
            "model": {"hidden_sizes": [64, 64]},
            "entropy": {"mode": "none"},
            "baseline": {"mode": "rloo"},
        },
        {
            "experiment_name": "entropy_decay_value",
            "display_name": "Value baseline + энтропия: линейный спад",
            "method": "Baseline-value+Entropy",
            "run_name": "pg_value_entropy_decay_mlp_64x64",
            "seeds": [42, 43, 44],
            "model": {"hidden_sizes": [64, 64]},
            "entropy": {"mode": "linear", "start": 0.02, "end": 0.0},
            "baseline": {"mode": "value"},
        },
    ]

    report_only_from_runs = os.environ.get("REPORT_ONLY_FROM_RUNS", "0") == "1"

    if base_config["clean_runs"] and not report_only_from_runs:
        clean_runs_dir(base_config["save_dir"])

    results_by_experiment = {}
    if report_only_from_runs:
        raw_results = collect_results_from_runs(base_config["save_dir"])
        for result in raw_results:
            exp = result["experiment_name"]
            if exp not in results_by_experiment:
                results_by_experiment[exp] = []
            results_by_experiment[exp].append(result)
    else:
        run_configs = expand_seed_runs(base_config, run_templates)
        run_results = run_parallel(run_configs, base_config["max_workers"])
        for cfg, result in run_results:
            exp = cfg["experiment_name"]
            if exp not in results_by_experiment:
                results_by_experiment[exp] = []
            results_by_experiment[exp].append(result)

    experiment_reports = []
    for exp_name, results in sorted(results_by_experiment.items(), key=lambda x: x[0]):
        report = build_experiment_report(base_config, exp_name, results)
        experiment_reports.append(report)

    build_global_rl_report(base_config, experiment_reports)
