from pathlib import Path

from utils import train_evaluate


if __name__ == "__main__":
    train_evaluate(
        data_path=Path(__file__).resolve().parent / "ncRNADrug_data_end.pth",
        num_epochs=300,
        batch_size=512,
        lr=0.0005,
        neg_ratio=1,
        cnn_channels=64,
        kernel_sizes=[3, 5, 7],
        hidden_dim=256,
        conv_layers=2,
        device="cuda:0",
        channels=1,
        use_attention=True,
        use_kfold=True,
    )
