from fastapi import FastAPI
from pydantic import BaseModel
from env.farm_env import FarmEnv

app = FastAPI()

# Initialize environment
env = FarmEnv()


# Action model (OpenEnv sends actions in this format)
class Action(BaseModel):
    action: str
    crop: str | None = None
    amount: int | None = None
    quantity: int | None = None


# RESET ENDPOINT
@app.post("/reset")
def reset():

    state = env.reset()

    return {
        "state": state
    }


# STATE ENDPOINT
@app.get("/state")
def state():

    return {
        "state": env.state()
    }


# STEP ENDPOINT
@app.post("/step")
def step(action: Action):

    state, reward, done, info = env.step(action.dict())

    return {
        "state": state,
        "reward": reward,
        "done": done,
        "info": info
    }