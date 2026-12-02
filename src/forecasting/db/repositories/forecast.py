from __future__ import annotations

from sqlalchemy.orm import Session

from forecasting.db.models.forecast import Forecast
from forecasting.schemas.forecast import ForecastCreate



class ForecastRepository:

    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, data: ForecastCreate) -> Forecast:

        forcast = Forecast(**data.model_dump(mode="json"))
        self._session.add(forcast)
        self._session.commit()
        self._session.refresh(forcast)
        return forcast

    def get(self, forcast_id: int) -> Forecast | None:
        return self._session.get(Forecast, id)

    def delete(self, forcast_id: int) -> bool:

        forcast = self.get(forcast_id)
        if forcast is None:
            return False
        self._session.delete(forcast)
        self._session.commit()
        return True