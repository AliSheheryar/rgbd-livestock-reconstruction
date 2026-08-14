"""End-to-end driver: capture -> reconstruct -> measure -> figures."""
from src import synth_capture, reconstruct, measure, figures


def main():
    synth_capture.main()
    reconstruct.main()
    measure.main()
    figures.main()


if __name__ == "__main__":
    main()
