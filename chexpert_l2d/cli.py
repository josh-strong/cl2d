import argparse
import sys

import torch

from .config import METHODS, RESULTS_DIR
from .experiments import print_summary, run_all_seeds, save_results
from .tbp import run_tbp_sanity_check


def build_parser():
    parser = argparse.ArgumentParser(description="Run hierarchical L2D experiments")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="List of random seeds")
    parser.add_argument("--num_seeds", type=int, default=5, help="Number of seeds if --seeds not provided")
    parser.add_argument("--expert", type=str, default="R9", help="Expert ID (R8, R9, R10)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--quiet", action="store_true", help="Reduce verbosity")
    parser.add_argument(
        "--loss_type",
        type=str,
        default="mozannar",
        choices=["mozannar", "mao", "rs"],
        help="Surrogate loss function",
    )
    parser.add_argument("--mao_q", type=float, default=0.0, help="q parameter for Mao loss")
    parser.add_argument("--methods", type=str, nargs="+", default=None, choices=METHODS, help="Methods to run")
    parser.add_argument(
        "--stopping_metric",
        type=str,
        default="au_sys_f1_instance_leaf",
        choices=[
            "au_sys_f1_label",
            "au_sys_f1_instance",
            "au_sys_f1_label_leaf",
            "au_sys_f1_instance_leaf",
        ],
        help="Early stopping metric",
    )
    parser.add_argument("--debug", action="store_true", help="Run TBP sanity checks before training")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.debug:
        print("\n" + "=" * 60)
        print("RUNNING TBP SANITY CHECK")
        print("=" * 60)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not run_tbp_sanity_check(device=device):
            print("ERROR: TBP sanity check failed. Aborting.")
            sys.exit(1)
        print("=" * 60 + "\n")

    if args.seeds is not None:
        seeds = args.seeds
    else:
        seeds = [42 + i * 111 for i in range(args.num_seeds)]

    print(f"Running H-L2D experiments with seeds: {seeds}")
    print(f"Expert: {args.expert}")
    print(f"Loss type: {args.loss_type}" + (f" (q={args.mao_q})" if args.loss_type == "mao" else ""))
    print(f"Early stopping metric: {args.stopping_metric}")

    all_results, detailed_results = run_all_seeds(
        seeds,
        expert_id=args.expert,
        verbose=not args.quiet,
        loss_type=args.loss_type,
        mao_q=args.mao_q,
        methods=args.methods,
        stopping_metric=args.stopping_metric,
    )

    print_summary(all_results, seeds)

    output_dir = args.output_dir or RESULTS_DIR
    save_results(
        all_results,
        detailed_results,
        seeds,
        args.expert,
        output_dir,
        loss_type=args.loss_type,
        mao_q=args.mao_q,
        stopping_metric=args.stopping_metric,
    )


if __name__ == "__main__":
    main()
