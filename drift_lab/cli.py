
"""Command line interface for drift-lab."""
from __future__ import annotations
import argparse, csv, json, random, sys
from .core import compare_numeric, compare_categorical

def _read_values(path, column=None):
    if path=="-": text=sys.stdin.read()
    else:
        with open(path,encoding="utf-8") as f: text=f.read()
    lines=[ln.strip() for ln in text.splitlines() if ln.strip()]
    if column is not None:
        rows=list(csv.DictReader(lines))
        if not rows or column not in rows[0]: raise SystemExit(f"column {column!r} not found in {path}")
        return [r[column] for r in rows]
    out=[]
    for ln in lines:
        out.extend(part.strip() for part in ln.replace(";",",").split(",") if part.strip())
    return out

def _fmt(result):
    lines=[]
    for k,v in result.items():
        if isinstance(v,dict):
            lines.append(f"{k}:")
            for kk,vv in v.items(): lines.append(f"  {kk}: {vv:.6g}" if isinstance(vv,float) else f"  {kk}: {vv}")
        elif isinstance(v,float): lines.append(f"{k}: {v:.6g}")
        else: lines.append(f"{k}: {v}")
    return "\n".join(lines)

def _emit(result,as_json):
    print(json.dumps(result,indent=2,ensure_ascii=False) if as_json else _fmt(result))

def main(argv=None):
    p=argparse.ArgumentParser(prog="drift-lab",description="Detect distribution drift between a reference and a current dataset (zero dependencies).")
    p.add_argument("--json",action="store_true",help="emit JSON")
    sub=p.add_subparsers(dest="cmd",required=True)
    d=sub.add_parser("demo",help="run a seeded synthetic drift demo")
    d.add_argument("--n",type=int,default=1000); d.add_argument("--shift",type=float,default=0.5)
    d.add_argument("--seed",type=int,default=42)
    n=sub.add_parser("numeric",help="compare two numeric files (one value per line or CSV column)")
    n.add_argument("reference"); n.add_argument("current")
    n.add_argument("--column",default=None); n.add_argument("--bins",type=int,default=10)
    c=sub.add_parser("categorical",help="compare two categorical files (one label per line or CSV column)")
    c.add_argument("reference"); c.add_argument("current"); c.add_argument("--column",default=None)
    g=sub.add_parser("generate",help="write synthetic reference/current CSVs")
    g.add_argument("--n",type=int,default=1000); g.add_argument("--shift",type=float,default=0.5)
    g.add_argument("--seed",type=int,default=42)
    g.add_argument("--reference-out",default="reference.csv"); g.add_argument("--current-out",default="current.csv")
    args=p.parse_args(argv)
    if args.cmd=="demo":
        rng=random.Random(args.seed)
        ref=[rng.gauss(0,1) for _ in range(args.n)]
        cur=[rng.gauss(args.shift,1.1) for _ in range(args.n)]
        print(f"Synthetic demo: n={args.n} per side, current ~ N({args.shift}, 1.1), seed={args.seed}")
        _emit(compare_numeric(ref,cur),args.json)
    elif args.cmd=="numeric":
        ref=[float(x) for x in _read_values(args.reference,args.column)]
        cur=[float(x) for x in _read_values(args.current,args.column)]
        _emit(compare_numeric(ref,cur,bins=args.bins),args.json)
    elif args.cmd=="categorical":
        _emit(compare_categorical(_read_values(args.reference,args.column),
                                   _read_values(args.current,args.column)),args.json)
    elif args.cmd=="generate":
        rng=random.Random(args.seed)
        with open(args.reference_out,"w",encoding="utf-8",newline="") as f:
            f.write("value\n"); [f.write(f"{rng.gauss(0,1):.6f}\n") for _ in range(args.n)]
        with open(args.current_out,"w",encoding="utf-8",newline="") as f:
            f.write("value\n"); [f.write(f"{rng.gauss(args.shift,1.1):.6f}\n") for _ in range(args.n)]
        print(f"wrote {args.reference_out} and {args.current_out} (n={args.n} each)")
    return 0
if __name__=="__main__":
    raise SystemExit(main())
