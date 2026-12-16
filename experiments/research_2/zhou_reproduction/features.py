"""Feature pools inferred from the 85-column GeneratedLabelledFlows schema."""

# The paper gives pool sizes and examples. These explicit lists make the
# field assignments auditable against the original CSV header.
FORWARD_ONLY = (
    "Source Port",
    "Total Fwd Packets", "Total Length of Fwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Fwd PSH Flags", "Fwd URG Flags", "Fwd Header Length", "Fwd Packets/s",
    "Avg Fwd Segment Size", "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Init_Win_bytes_forward", "act_data_pkt_fwd", "min_seg_size_forward",
)
BACKWARD_ONLY = (
    "Destination Port",
    "Total Backward Packets", "Total Length of Bwd Packets",
    "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Bwd PSH Flags", "Bwd URG Flags", "Bwd Header Length", "Bwd Packets/s",
    "Avg Bwd Segment Size", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_backward",
)
SHARED = (
    "Protocol", "Flow Duration", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
)
POOLS = {"forward": FORWARD_ONLY + SHARED, "backward": BACKWARD_ONLY + SHARED}

# Keep all unique numeric feature columns available to the single-AE baseline.
# Packet Length Variance is retained here and omitted from both candidate
# pools as a duplicate statistic of Packet Length Std.
BASELINE_COLUMNS = FORWARD_ONLY + BACKWARD_ONLY + SHARED + ("Packet Length Variance",)
METADATA_COLUMNS = ("Flow ID", "Source IP", "Destination IP", "Timestamp")
GROUP_SIZES = (20, 30, 40)
