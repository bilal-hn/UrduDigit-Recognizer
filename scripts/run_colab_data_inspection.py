"""Run the data inspection notebook in an existing Colab session."""

import argparse

from run_colab_training import colab_exec, sync_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="An existing Colab session name")
    args = parser.parse_args()

    sync_source(args.session)
    colab_exec(args.session, "notebooks/03_data_inspection.ipynb")


if __name__ == "__main__":
    main()
