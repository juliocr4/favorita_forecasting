from forecasting.db.models.base import Base

from sqlalchemy import Integer, Text, Date, ForeignKey, Float
from sqlalchemy.orm import Mapped, mapped_column

from datetime import date

class Train(Base):

    __tablename__ = "train"
    __table_args__ = (
        {"schema": "data"}
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    date: Mapped[date] = mapped_column(Date)
    store_nbr: Mapped[int] = mapped_column(Integer, ForeignKey("favorita_forecast.data.stores.store_nbr"))
    family: Mapped[str] = mapped_column(Text)
    sales: Mapped[float] = mapped_column(Float)
    onpromotion: Mapped[int] = mapped_column(Integer)