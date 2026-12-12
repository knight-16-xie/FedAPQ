"""Single source of truth for the per-round budget CSV filename.

Used by main.py (writer) and run_baseline_reproduce.py (overwrite guard) so
the two can never drift apart. Protocol v2 adds dataset and model to the
name — the G0.1 fix for the CIFAR-100/CIFAR-10 collision where identical
run_tags overwrote each other's results.
"""


def budget_csv_name(algorithm, selection_strategy, run_tag, dataset, model,
                    budget, dynamic_type, seed) -> str:
    tag = "_{}".format(run_tag) if run_tag else ""
    return "{algo}_{sel}{tag}_{ds}_{md}_K{K}_{dyn}_seed{sd}.csv".format(
        algo=algorithm,
        sel=selection_strategy,
        tag=tag,
        ds=dataset,
        md=model,
        K=budget,
        dyn=dynamic_type,
        sd=seed,
    )
