from openpi_client import websocket_client_policy
from openpi.policies import ur5e_policy
client = websocket_client_policy.WebsocketClientPolicy(host="100.101.84.9", port=8000)
obs = ur5e_policy.make_ur5e_example()
client.infer(obs)