import json, os, socket, struct, sys
H = os.path.dirname(os.path.abspath(__file__))
for n in sys.argv[2].split(","):
    a = json.load(open(f"{H}/out/addr_{sys.argv[1]}_{n}")); c = socket.create_connection((a["host"], a["port"])); c.sendall(open(H + "/token", "rb").read() + struct.pack("<BI", 99, 0)); c.close(); os.remove(f"{H}/out/addr_{sys.argv[1]}_{n}")
