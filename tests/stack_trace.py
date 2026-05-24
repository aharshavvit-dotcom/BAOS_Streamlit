import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import traceback
from data_layer.spec_ingest import build_port_master

try:
    build_port_master('chennai', 'sample_data/Berth_configurations.xlsx', 'sample_data/Operational_Capability_of_Berth.xlsx')
    print("Success")
except Exception as e:
    with open("tests/error.log", "w") as f:
        traceback.print_exc(file=f)
    print("Error written to tests/error.log")
