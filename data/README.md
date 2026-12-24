# Inputs

The first notebook cell downloads [COIL 2000](https://archive.ics.uci.edu/dataset/125/insurance+company+benchmark+coil+2000) directly from UCI, verifies the archive hash and caches it as `raw/coil.zip`. If offline, place the original archive there. The source dictionary maps each field to the original insurance product or area statistic. See the terms and attribution in TicDataDescr.txt. This analysis is for non-commercial research. No source rows are redistributed.

Use the project root as the working directory. No interim or processed rows need to be written to disk. The optional session loader works with a separate confidential extract. Without that extract the public notebook still runs in full.
