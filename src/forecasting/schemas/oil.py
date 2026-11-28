
from pydantic import BaseModel, ConfigDict
from datetime import date


class OilCreate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    date: date
    dcoilwtico: float