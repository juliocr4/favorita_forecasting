from forecasting.db.models.base import Base

from sqlalchemy import Date, Float
from sqlalchemy.orm import Mapped, mapped_column

from datetime import date


class Oil(Base):

    __tablename__ = "oil"
    __table_args__ = (
        {"schema": "data"}
    )

    date: Mapped[date] = mapped_column(Date, primary_key=True)
    dcoilwtico: Mapped[float] = mapped_column(Float)