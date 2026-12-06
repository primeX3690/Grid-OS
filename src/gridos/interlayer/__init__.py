"""Inter-layer links: how the five GRID-OS layers hand data to each other (design note, part 3).

l1_l2  Microsecond telemetry pipeline      Layer 1 state vector -> signed, replicated ledger stream
l2_l3  Secure packet validator             Layer 2 ledger -> validated topology/state -> Layer 3 energy packets
l3_l4  Local control interrupt             Layer 4 watches Layer 3 routes; overflow -> route change + storage trigger
l4_l5  Macro strategic polling             Layer 5 polls Layer 4; policy/forecast decisions flow back as signed config
"""
