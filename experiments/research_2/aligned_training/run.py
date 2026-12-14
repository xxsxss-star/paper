"""Run the full CICIDS2017 experiment with scoring-specific loss features."""

from experiments.research_2.full_dataset_scoring.run import main


if __name__ == "__main__":
    main(align_loss_to_score=True)
