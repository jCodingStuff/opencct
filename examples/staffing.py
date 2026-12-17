"""Compare two staffing plans with exponential arrival intervals."""

from datetime import timedelta

from opencct import Constant, Exponential, TimeUnit, simulate


def main() -> None:
    arrivals = (
        Exponential(rate=60 / 31, unit=TimeUnit.MINUTES),
        Exponential(rate=60 / 59, unit=TimeUnit.MINUTES),
    )
    # Columns are Sales and Support. Rows are Sales-only and cross-trained.
    sales_service = Constant(timedelta(minutes=2))
    services = ((sales_service, None), (sales_service, Constant(timedelta(minutes=3))))
    for cross_trained in (2, 4):
        # Fixed service times consume no random draws, so both plans see the same arrivals.
        result = simulate(
            arrival_distributions=arrivals,
            agents_per_type=(4, cross_trained),
            service_distributions=services,
            cutoff=timedelta(hours=1),
            seed=42,
        )
        average = result.average_wait_seconds
        wait = f"{average:.1f} s" if average is not None else "n/a"
        print(
            f"4 Sales + {cross_trained} cross-trained: "
            f"{result.served} served, {result.waiting} waiting, {wait} average wait"
        )


if __name__ == "__main__":
    main()
