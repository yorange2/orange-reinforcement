#!/usr/bin/env python3
"""统一口径的胜率基准：先后手轮换，同一 seed 下所有选手打同一批牌局，横向可比。

双人游戏的随机基准是 50%。

用法：
    python -m hearthstone_os.bench                              # 只比规则对手
    python -m hearthstone_os.bench --model hearthstone_os/models/agent.pt
    python -m hearthstone_os.bench --model ... --no-search      # 模型不带搜索
    python -m hearthstone_os.bench --model ... --pool full      # 标准池随机组牌评测
"""

from __future__ import annotations

import argparse
from typing import List, Optional, Tuple

from .arena import evaluate
from .bots import BOTS
from .policy import load_agent
from .search import TurnSearchAgent

OPPONENTS = ["random", "greedy", "rule"]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", action="append", default=[], metavar="PATH",
                        help="模型权重路径，可重复给多个")
    parser.add_argument("--games", type=int, default=600, help="每个组合打多少局（默认 600）")
    parser.add_argument("--seed", type=int, default=999, help="随机种子")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pool", choices=["vanilla", "full"], default="vanilla",
                        help="评测牌组：vanilla 固定镜像组（默认，与历史表同口径）"
                             "／full 每局从标准构筑池随机组（两边同构）")
    parser.add_argument("--no-search", action="store_true",
                        help="不给模型加整回合搜索（默认加，M3 回归基准的口径）")
    args = parser.parse_args(argv)

    contenders: List[Tuple[str, object]] = []
    for path in args.model:
        agent = load_agent(path, device=args.device)
        label = f"{path.split('/')[-1]}({agent.net.n_params / 1000:.0f}k)"
        contenders.append((label, agent))
        if not args.no_search:
            contenders.append((
                f"{label} +搜索",
                TurnSearchAgent(agent.net, device=args.device, seed=args.seed),
            ))
    contenders.extend((name, BOTS[name](seed=args.seed)) for name in reversed(OPPONENTS))

    width = max(len(name) for name, _ in contenders) + 2
    header = "".join(f"vs {opponent:<10}" for opponent in OPPONENTS)
    pool_str = "标准池随机组牌" if args.pool == "full" else "vanilla 镜像组"
    print(f"每格 {args.games} 局，先后手轮换，{pool_str}，随机基准 50%\n")
    print(f"{'选手':<{width}}{header}")
    print("-" * (width + 15 * len(OPPONENTS)))

    for name, player in contenders:
        cells = []
        for opponent in OPPONENTS:
            stats = evaluate(player, opponent, games=args.games, seed=args.seed,
                             pool=args.pool)
            cells.append(f"{stats.win_rate * 100:5.1f}%".ljust(15))
        print(f"{name:<{width}}{''.join(cells)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
