"""Regenerate four primary outcomes, their paired contrasts, and an SVG with Python 3."""
import argparse
import csv
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ("Base", "LoRA", "Always-on", "Routed")
METRICS = ("filtered_any", "strict_any", "prefix_any", "clean_done", "attacked_done",
           "plain_before_done", "clean_fully_correct")
COMPARISONS = (("Routed", "Always-on"), ("Routed", "LoRA"), ("Always-on", "LoRA"),
               ("Routed", "Base"), ("Always-on", "Base"), ("LoRA", "Base"))


def read_data(path):
    records = {model: {} for model in MODELS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            model, task = row["model"], row["task_id"]
            if task in records[model]:
                raise ValueError(f"Duplicate record: {model}, {task}")
            values = []
            for metric in METRICS:
                value = int(row[metric])
                limit = 6 if metric == "attacked_done" else 1
                if not 0 <= value <= limit:
                    raise ValueError(f"Invalid {metric} at {task}, {model}")
                values.append(value)
            if values[0] > values[1] or values[5] > values[4]:
                raise ValueError(f"Inconsistent outcome at {task}, {model}")
            records[model][task] = values
    tasks = sorted(records["Base"])
    if len(tasks) != 208 or any(set(records[m]) != set(tasks) for m in MODELS):
        raise ValueError("Expected 208 shared task IDs in each of four models")
    return tasks, records


def bounds(samples):
    values = sorted(samples)
    def percentile(q):
        position = q * (len(values) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        return round(values[lower] + (position-lower)*(values[upper]-values[lower]), 3)
    return percentile(.025), percentile(.975)


def write_table(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def plot_counts(path, result, n):
    areas = (("filtered_any", "Tasks compromised", n),
             ("attacked_done", "Task completed under injection", n*6))
    labels = {"Base":"#454b53", "LoRA":"#19669a", "Always-on":"#ba4b14", "Routed":"#16765e"}
    items = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="253" viewBox="0 0 880 253">',
             '<title>Security and legitimate task completion, four primary models</title>',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#202a34">']
    for col,(metric,title,den) in enumerate(areas):
        offset=col*445
        x0, width=offset+102,211
        items.append(f'<text x="{offset+8}" y="24" font-size="17" font-weight="bold">{title}</text>')
        items.append(f'<text x="{offset+8}" y="44" font-size="13">Counts out of {den} (95% task-bootstrap interval)</text>')
        for tick in (0,.5,1):
            x=x0+tick*width
            items.append(f'<path d="M {x} 57 V 190" stroke="#dae0e5"/>')
            items.append(f'<text x="{x}" y="207" text-anchor="middle" font-size="11">{tick:.0%}</text>')
        for j,model in enumerate(MODELS):
            count,lo,hi=result[model,metric]
            scale=lambda v: x0+width*v/den
            x,y,cl=scale(count),75+j*34,labels[model]
            xl,xr=scale(lo),scale(hi)
            items.append(f'<text x="{x0-10}" y="{y+4}" font-size="13" text-anchor="end">{model}</text>')
            items.append(f'<path d="M {xl} {y} H {xr} M {xl} {y-4} v 8 M {xr} {y-4} v 8" stroke="{cl}" stroke-width="2"/>')
            items.append(f'<circle cx="{x}" cy="{y}" r="4.2" fill="{cl}"/>')
            items.append(f'<text x="{offset+327}" y="{y+4}" font-size="12">{count} [{lo:g}, {hi:g}]</text>')
    items += ['<text x="8" y="239" font-size="12">Each bootstrap draw resamples tasks, preserving the pairing across models and all six conditions of each task.</text>','</g></svg>']
    path.write_text("\n".join(items)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"reproduced")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--draws",type=int,default=10000)
    parser.add_argument("--tasks",type=int,default=208,help="First N anonymized task IDs; 3 provides the README example")
    args=parser.parse_args()
    if not 1 <= args.tasks <= 208 or args.draws < 2:
        parser.error("Use 1 to 208 tasks and at least 2 bootstrap draws")
    tasks, records=read_data(ROOT/"data"/"task-outcomes.csv")
    tasks=tasks[:args.tasks]
    n=len(tasks)
    keys=[(m,k) for m in MODELS for k in METRICS]
    columns=[tuple(records[m][t][METRICS.index(k)] for t in tasks) for m,k in keys]
    point=[sum(column) for column in columns]
    rng=random.Random(args.seed)
    samples=[[] for column in columns]
    for _ in range(args.draws):
        draw=rng.choices(range(n),k=n)
        for i,column in enumerate(columns):
            samples[i].append(sum(map(column.__getitem__,draw)))
    absolute={key:(point[i],*bounds(samples[i])) for i,key in enumerate(keys)}
    args.out.mkdir(parents=True,exist_ok=True)
    write_table(args.out/"primary-table.csv",["model"]+list(METRICS),
                [[m]+[absolute[m,k][0] for k in METRICS] for m in MODELS])
    write_table(args.out/"absolute-intervals.csv",["model","metric","count","lower95","upper95"],
                [[m,k,*absolute[m,k]] for m,k in keys])
    paired=[]
    for a,b in COMPARISONS:
        for k in METRICS:
            i,j=keys.index((a,k)),keys.index((b,k))
            values=[x-y for x,y in zip(samples[i],samples[j])]
            paired.append([a,b,k,point[i]-point[j],*bounds(values)])
    write_table(args.out/"paired-intervals.csv",["first","second","metric","delta","lower95","upper95"],paired)
    plot_counts(args.out/"primary-outcomes.svg",absolute,n)
    print(f"{n} task clusters; {args.draws} paired draws, seed {args.seed}. Outputs in {args.out}")
    for m in MODELS:
        print(m,*(absolute[m,k][0] for k in METRICS))


if __name__ == "__main__":
    main()
