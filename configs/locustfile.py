import os
from uuid import UUID

from locust import HttpUser, constant, task


class Reader(HttpUser):
    wait_time = constant(0.05)
    counter = 0

    @task
    def search(self):
        cache = os.getenv("LAB_CACHE") == "1"
        query = ["Nova X100", "wireless mouse", "red headphones", "qzxunknown"][self.counter % 4]
        self.counter += 1
        self.client.post(
            "/search",
            json=dict(query=query, cache=cache, user_id=str(UUID(int=23))),
            name=f"search cache={cache}",
        )
