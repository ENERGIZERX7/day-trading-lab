"""Phase 0: download + cache + validate data, print the data-quality summary."""
from concurrent.futures import ThreadPoolExecutor

from . import config as C
from . import data


def main():
    jobs = [(s, m) for s in C.SYMBOLS for m in data._months(C.DATA_START, C.DATA_END)]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda a: data.download_month(*a), jobs))
    print(f"downloaded/verified {len(jobs)} monthly archives (sha256 checked)")
    data.ingest()
    rep = data.quality_report()
    data.print_quality_summary(rep)


if __name__ == "__main__":
    main()
