"""Run the TargetCall filtering pipeline."""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path


MODEL_SETTINGS = {
    "default": (512, "default"),
    "TINYX0111": (1600, "tinynoskipx0111"),
    "TINYX011": (3200, "tinynoskipx011"),
    "TINYX011_PURE_MIXER_INT8": (32, "pure-mixer-int8"),
    "TINYX01": (6400, "tinynoskipx01"),
    "TINYX2": (12800, "tinynoskipx2"),
    "TINYX3": (25600, "tinynoskipx3"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reads_directory")
    parser.add_argument("reference")
    parser.add_argument("model", choices=MODEL_SETTINGS)
    parser.add_argument("output_directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batchsize", type=int)
    parser.add_argument("--max-reads", type=int, default=0)
    return parser.parse_args()


def fastq_to_fasta(fastq_path, fasta_path):
    """Write the sequence and quality header lines of a FASTQ as FASTA."""
    with open(fastq_path) as fastq_file, open(fasta_path, "w") as fasta_file:
        for index, line in enumerate(fastq_file):
            if index % 4 in (0, 1):
                fasta_file.write(line.strip() + "\n")
    os.remove(fastq_path)


def extract_filtered(sam_path, readids_path):
    """Write the read IDs of reads that aligned to the reference."""
    is_paf = str(sam_path).endswith(".paf")
    alignments = {}
    with open(sam_path) as sam_file:
        for line in sam_file:
            if line.startswith("@"):
                continue
            words = line.split()
            if not words:
                continue
            if words[0] not in alignments:
                alignments[words[0]] = "not aligned"
            reference = words[5] if is_paf else words[2]
            if reference != "*":
                alignments[words[0]] = "aligned"
    with open(readids_path, "w") as readids_file:
        for read_id, status in alignments.items():
            if status == "aligned":
                readids_file.write(read_id + "\n")


def run(args):
    repository = Path(__file__).resolve().parent
    model_directory = repository / "checkpoints" / args.model
    output_directory = Path(args.output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    default_batchsize, modeltype = MODEL_SETTINGS[args.model]
    batchsize = args.batchsize or default_batchsize
    fastq_path = output_directory / "output.fastq"
    fasta_path = output_directory / "output.fasta"
    sam_path = output_directory / "output.sam"
    readids_path = output_directory / "readids.txt"

    basecaller_command = [
        sys.executable,
        "-m",
        "bonito",
        "basecaller",
        str(model_directory),
        str(Path(args.reads_directory).resolve()),
        "--batchsize",
        str(batchsize),
        "--modeltype",
        modeltype,
        "--device",
        args.device,
    ]
    if args.max_reads:
        basecaller_command.extend(["--max-reads", str(args.max_reads)])

    print("\n" + " ".join(basecaller_command))
    with fastq_path.open("w") as fastq_file:
        subprocess.run(
            basecaller_command,
            cwd=repository,
            stdout=fastq_file,
            check=True,
        )

    print("\nfastq_to_fasta {} {}".format(fastq_path, fasta_path))
    fastq_to_fasta(fastq_path, fasta_path)

    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        bundled_minimap2 = repository / "tools" / "minimap2-aarch64" / "minimap2"
    else:
        bundled_minimap2 = repository / "tools" / "minimap2"
    minimap2 = str(bundled_minimap2) if bundled_minimap2.exists() else "minimap2"
    alignment_command = [
        minimap2,
        "-a",
        "-x",
        "map-ont",
        "-t",
        "16",
        str(Path(args.reference).resolve()),
        str(fasta_path),
    ]
    print("\n" + " ".join(alignment_command))
    with sam_path.open("w") as sam_file:
        subprocess.run(alignment_command, stdout=sam_file, check=True)

    print("\nextract_filtered {} {}".format(sam_path, readids_path))
    extract_filtered(sam_path, readids_path)


if __name__ == "__main__":
    run(parse_args())
