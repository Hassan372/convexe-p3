import csv
import math

from lander.params import P
from lander.lcvx import (
    LanderSOCP,
    solve_min_fuel,
    solve_min_landing_error,
)
from lander.pointmass import run_b1


def make_guidance(certify):
    """
    Create a guidance function and a minimum-landing-error function.

    First try minimum fuel. If no acceptable solution is found,
    use the two-stage minimum-landing-error method.
    """

    fuel_problem = LanderSOCP(p=P, g=P.g)

    d_star_cache = {}

    def case_key(x0, m0=None):
        return (tuple(x0), m0)

    def guidance(x0, m0=None):
        key = case_key(x0, m0)

        # First attempt: minimum fuel
        solution, _ = solve_min_fuel(
            fuel_problem,
            x0,
            m0=m0,
            certify=certify,
        )

        if solution is not None:
            return solution

        # Fallback: two-stage minimum landing error
        solution, d_star, _ = solve_min_landing_error(
            P,
            x0,
            m0=m0,
            g=P.g,
            certify=certify,
        )

        d_star_cache[key] = d_star

        return solution

    def d_star_fn(x0, m0=None):
        key = case_key(x0, m0)

        if key not in d_star_cache:
            _, d_star, _ = solve_min_landing_error(
                P,
                x0,
                m0=m0,
                g=P.g,
                certify=certify,
            )
            d_star_cache[key] = d_star

        return d_star_cache[key]

    return guidance, d_star_fn


def save_csv(rows, filename):
    """Save benchmark results using Python's standard csv library."""

    if not rows:
        print("No results to save:", filename)
        return

    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)

    with open(filename, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", filename)


def print_results(title, rows):
    print("\n" + title)
    print("-" * 100)

    if not rows:
        print("No results.")
        return

    columns = [
        "case",
        "landed",
        "d_land",
        "fuel",
        "fuel_s",
        "gap",
        "viol_T",
        "viol_gs",
        "t_solve",
    ]

    # Only display columns that are present in the results.
    columns = [
        column for column in columns
        if any(column in row for row in rows)
    ]

    print(" | ".join(f"{column:>12}" for column in columns))
    print("-" * 100)

    for row in rows:
        values = []

        for column in columns:
            value = row.get(column, "")

            if isinstance(value, float):
                if math.isinf(value):
                    value = "inf"
                elif math.isnan(value):
                    value = "nan"
                else:
                    value = f"{value:.4f}"

            values.append(f"{str(value):>12}")

        print(" | ".join(values))


def print_summary(rows):
    successful = [
        row for row in rows
        if row.get("ok", True)
    ]

    landed = [
        row for row in successful
        if row.get("landed", False)
    ]

    print("\nSummary")
    print("-" * 40)
    print("Total cases:", len(rows))
    print("Successful solutions:", len(successful))
    print("Successful landings:", len(landed))

    if successful:
        fuels = [
            row["fuel"] for row in successful
            if row.get("fuel") is not None
        ]

        gaps = [
            row["gap"] for row in successful
            if row.get("gap") is not None
        ]

        if fuels:
            print("Mean fuel [kg]:", f"{sum(fuels) / len(fuels):.4f}")

        if gaps:
            print("Maximum relaxation gap:", f"{max(gaps):.6f}")


def main():

    # --------------------------------------------------
    # 1. Benchmark without lossless certification
    # --------------------------------------------------

    guidance, d_star_fn = make_guidance(certify=False)

    results_uncertified = run_b1(
        guidance,
        d_star_fn=d_star_fn,
    )

    print_results(
        "B1 RESULTS - WITHOUT CERTIFICATION",
        results_uncertified,
    )

    print_summary(results_uncertified)

    save_csv(
        results_uncertified,
        "b1_uncertified.csv",
    )

    # --------------------------------------------------
    # 2. Benchmark with lossless certification
    # --------------------------------------------------

    guidance, d_star_fn = make_guidance(certify=True)

    results_certified = run_b1(
        guidance,
        d_star_fn=d_star_fn,
    )

    print_results(
        "B1 RESULTS - WITH CERTIFICATION",
        results_certified,
    )

    print_summary(results_certified)

    save_csv(
        results_certified,
        "b1_certified.csv",
    )


if __name__ == "__main__":
    main()S