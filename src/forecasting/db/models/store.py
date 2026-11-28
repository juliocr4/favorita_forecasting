from forecasting.db.models.base import Base

from sqlalchemy import Integer, Text
from sqlalchemy.orm import Mapped, mapped_column


class Store(Base):

    __tablename__ = "stores"
    __table_args__ = (
        {"schema": "data"}
    )

    store_nbr: Mapped[int] = mapped_column(primary_key=True)
    city: Mapped[str] = mapped_column(Text)
    state: Mapped[str] = mapped_column(Text)
    type: Mapped[str] = mapped_column(Text)
    cluester: Mapped[int] = mapped_column(Integer)