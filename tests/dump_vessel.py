import sys
sys.path.insert(0, ".")
from optimization_engine.vessel_type_knowledge import get_vessel_requirements
req = get_vessel_requirements('CHEMICAL TANKER')

from data_layer.port_store import load_port_config
cfg = load_port_config('chennai')
bd1 = next((b for b in cfg['berths'] if b['berth_code'] == '5355'), None)

out = "Vessel Requirements:\n"
out += str(req) + "\n\n"
out += "BD1 Config:\n"
out += str(bd1) + "\n"

with open("tests/debug_vessel.txt", "w") as f:
    f.write(out)
