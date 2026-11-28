from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StoreCreate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    store_nbr: int
    city: str
    state: str
    type: str
    cluester: int