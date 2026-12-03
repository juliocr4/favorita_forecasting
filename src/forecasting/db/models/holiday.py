from forecasting.db.models.base import Base

from sqlalchemy import Date, Boolean, Text
from sqlalchemy.orm import Mapped, mapped_column

from datetime import date


class Holiday(Base):

    __tablename__ = "holidays"
    __table_args__ = (
        {"schema": "data"}
    )

    holiday_id: Mapped[int] = mapped_column(primary_key=True)
    date: Mapped[date] = mapped_column(Date)
    type: Mapped[str] = mapped_column(Text)
    locale: Mapped[str] = mapped_column(Text)
    locale_name: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text)
    transferred: Mapped[bool] = mapped_column(Boolean)