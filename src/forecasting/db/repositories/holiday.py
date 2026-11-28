from __future__ import annotations

from sqlalchemy.orm import Session

from forecasting.db.models import Holiday
from forecasting.schemas import HolidayCreate



class HolidayRepository:

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, data: HolidayCreate) -> Holiday:

        holiday = Holiday(**data.model_dump(mode="json"))
        self._session.add(holiday)
        self._session.commit()
        self._session.refresh(holiday)
        return holiday

    def get(self, holiday_id: int) -> Holiday | None:
        return self._session.get(Holiday, holiday_id)

    def delete(self, holiday_id: int) -> bool:

        holiday = self.get(holiday_id)
        if holiday is None:
            return False
        self._session.delete(holiday)
        self._session.commit()
        return True