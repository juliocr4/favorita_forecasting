DROP SCHEMA IF EXISTS data;
CREATE SCHEMA IF NOT EXISTS data;

DROP TABLE IF EXISTS data.holidays;
CREATE TABLE data.holidays (
    holiday_id SERIAL PRIMARY KEY,
    "date" DATE,
    type TEXT,
    locale TEXT,
    description TEXT,
    transferred BOOL
);

DROP TABLE IF EXISTS data.oil;
CREATE TABLE data.oil (
    "date" DATE PRIMARY KEY,
    dcoilwtico FLOAT
);

DROP TABLE IF EXISTS data.stores;
CREATE TABLE data.stores (
    store_nbr INT PRIMARY KEY,
    city TEXT,
    state TEXT,
    type TEXT,
    cluster INT
);

DROP TABLE IF EXISTS data.transactions;
CREATE TABLE data.transactions (
    "date" DATE,
    store_nbr INT,
    transactions INT,
    PRIMARY KEY ("date", store_nbr),
    CONSTRAINT fk_stores
        FOREIGN KEY (store_nbr)
        REFERENCES data.stores(store_nbr)
);

DROP TABLE IF EXISTS data.train;
CREATE TABLE data.train (
    id INT PRIMARY KEY,
    "date" DATE,
    store_nbr INT,
    family TEXT,
    sales FLOAT,
    onpromotion INT,
    CONSTRAINT fk_stores
        FOREIGN KEY (store_nbr)
        REFERENCES data.stores(store_nbr)
);

DROP TABLE IF EXISTS data.test;
CREATE TABLE data.test (
    id INT PRIMARY KEY,
    "date" DATE,
    store_nbr INT,
    family TEXT,
    onpromotion INT,
    CONSTRAINT fk_stores
        FOREIGN KEY (store_nbr)
        REFERENCES data.stores(store_nbr)
);

