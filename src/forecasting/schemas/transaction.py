from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from datetime import date


class TransactionCreate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    date: date
    store_nbr: int
    transactions: int