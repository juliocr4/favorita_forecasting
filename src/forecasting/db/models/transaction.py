from forecasting.db.models.base import Base

from sqlalchemy import Integer, ForeignKey, Date
from sqlalchemy.orm import Mapped, mapped_column

from datetime import date

class Transaction(Base):

    __tablename__ = "transactions"
    __table_args__ = (
        {"schema": "data"}
    )

    date: Mapped[date] = mapped_column(Date, primary_key=True)
    store_nbr: Mapped[int] = mapped_column(Integer, ForeignKey("favorita_forecast.data.stores.store_nbr"), primary_key=True)
    transactions: Mapped[int] = mapped_column(Integer)