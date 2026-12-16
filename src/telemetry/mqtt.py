"""Optional MQTT publisher (needs requirements-integrations.txt)."""

import json
from collections.abc import Iterable


def publish(readings: Iterable[dict[str, float]], host: str, port: int = 1883, topic: str = "plant/dryer01") -> int:
    import paho.mqtt.client as mqtt

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.connect(host, port)
    client.loop_start()
    count = 0
    try:
        for reading in readings:
            client.publish(topic, json.dumps(reading), qos=1).wait_for_publish(timeout=10)
            count += 1
    finally:
        client.disconnect()
        client.loop_stop()
    return count
