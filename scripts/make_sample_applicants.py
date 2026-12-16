from loan_predictor import config
from loan_predictor.data import sample_applicants


def main() -> None:
    """Write the demo batch file used by the Streamlit app and the API docs."""
    sample = sample_applicants()
    config.SAMPLE_BATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(config.SAMPLE_BATCH_PATH, index=False)
    print(f"Wrote {len(sample)} applicants to {config.SAMPLE_BATCH_PATH}")


if __name__ == "__main__":
    main()
