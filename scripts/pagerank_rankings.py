"""Season PageRank rankings from game results only (wins and final scores).

Two variants, both from rankers.py:
  wins         every result sends one unit of rank from loser to winner
  points+keep  each team sends rank to opponents in proportion to the points
               they scored on it, and keeps rank in proportion to its own points
Uses only the chosen season's completed games through a given week (a pure
resume ranking, no prior-season carryover). FCS opponents are nodes in the
graph but only FBS teams are ranked.

  python scripts/pagerank_rankings.py --season 2026 --weeks 13 14
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.cfbrank.data import build_games
from src.cfbrank.rankers import _pagerank, _result_edges

RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))


def pagerank_scores(games: pd.DataFrame, weight: str, damping: float = 0.85) -> pd.Series:
    nodes = sorted(set(games.home_team) | set(games.away_team))
    edges = []
    for r in games.itertuples(index=False):
        edges.extend(_result_edges(r.home_team, r.away_team, r.home_points, r.away_points,
                                   r.home_win, 1.0, weight, 28.0))
    return pd.Series(_pagerank(nodes, edges, damping=damping))


def records(games: pd.DataFrame) -> pd.DataFrame:
    w = pd.concat([games.loc[games.home_win == 1, "home_team"], games.loc[games.home_win == 0, "away_team"]]).value_counts()
    l = pd.concat([games.loc[games.home_win == 0, "home_team"], games.loc[games.home_win == 1, "away_team"]]).value_counts()
    rec = pd.DataFrame({"W": w, "L": l}).fillna(0).astype(int)
    rec["record"] = rec.W.astype(str) + "-" + rec.L.astype(str)
    return rec


def rank_table(games: pd.DataFrame, fbs: set) -> pd.DataFrame:
    rec = records(games)
    out = {}
    for name, weight in [("points_keep", "points_keep"), ("wins", "win")]:
        s = pagerank_scores(games, weight)
        s = s[s.index.isin(fbs)].sort_values(ascending=False)
        out[f"{name}_rank"] = pd.Series(np.arange(1, len(s) + 1), index=s.index)
        out[f"{name}_score"] = (100 * s / s.max()).round(1)
    t = pd.DataFrame(out).join(rec[["record"]])
    return t.sort_values("points_keep_rank")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--weeks", type=int, nargs="+", default=[13, 14])
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    g = build_games()
    s = g[(g.season == a.season) & (g.season_type == "regular")]
    fbs = set(s[s.home_division == "fbs"].home_team) | set(s[s.away_division == "fbs"].away_team)
    tables = {}
    for wk in a.weeks:
        sub = s[s.week <= wk]
        t = rank_table(sub, fbs)
        tables[wk] = t
        path = os.path.join(RES, f"pagerank_{a.season}_wk{wk}.csv")
        t.rename_axis("team").to_csv(path)
        print(f"\n=== {a.season} through week {wk} ({len(sub)} games, last {pd.to_datetime(sub.start_date).max():%b %d}) ===")
        print(t.head(a.top).to_string())
        print(f"saved {path}")
    if len(a.weeks) == 2:
        w0, w1 = a.weeks
        mv = tables[w0][["points_keep_rank", "wins_rank"]].merge(
            tables[w1][["points_keep_rank", "wins_rank"]], left_index=True, right_index=True,
            suffixes=(f"_wk{w0}", f"_wk{w1}"))
        mv["pk_move"] = mv[f"points_keep_rank_wk{w0}"] - mv[f"points_keep_rank_wk{w1}"]
        mv["win_move"] = mv[f"wins_rank_wk{w0}"] - mv[f"wins_rank_wk{w1}"]
        mv.rename_axis("team").to_csv(os.path.join(RES, f"pagerank_{a.season}_movement.csv"))


if __name__ == "__main__":
    main()
