from forecasting.db.models.base import Base

from sqlalchemy import Integer, Text, Date, ForeignKey, Float, Boolean, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column

from datetime import date, datetime

class Forecast(Base):

    __tablename__ = "fsales"
    __table_args__ = (
        {"schema": "forecasts"}
    )

    forecast_id: Mapped[int] = mapped_column(primary_key=True)
    forecast_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    date: Mapped[date] = mapped_column(Date, nullable=False)
    store_nbr: Mapped[int] = mapped_column(Integer, ForeignKey("data.stores.store_nbr"), nullable=False)
    family: Mapped[str] = mapped_column(Text, nullable=False)
    sales: Mapped[float] = mapped_column(Float, nullable=False)
    onpromotion: Mapped[int] = mapped_column(Integer, nullable=True)
    city: Mapped[str] = mapped_column(Text, nullable=True)
    state: Mapped[str] = mapped_column(Text, nullable=True)
    type_: Mapped[str] = mapped_column("type", Text, nullable=True)
    cluster: Mapped[int] = mapped_column(Integer, nullable=True)
    is_local: Mapped[bool] = mapped_column(Boolean, nullable=True)
    is_regional: Mapped[bool] = mapped_column(Boolean, nullable=True)
    is_national: Mapped[bool] = mapped_column(Boolean, nullable=True)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
