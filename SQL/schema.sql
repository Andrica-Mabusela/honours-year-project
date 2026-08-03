-- USERS
CREATE TABLE users (
    user_id         SERIAL PRIMARY KEY,
    first_name      VARCHAR(255),
    last_name       VARCHAR(255),
    mobile_number   VARCHAR(20),
    email           VARCHAR(255) UNIQUE
);

-- VEHICLES
CREATE TABLE vehicles (
    vehicle_id          SERIAL PRIMARY KEY,
    user_id             INT NOT NULL REFERENCES users(user_id),
    registration_number VARCHAR(20) UNIQUE NOT NULL,
    vehicle_make        VARCHAR(100),
    vehicle_model       VARCHAR(100),
    vehicle_year        INT
);

-- VIDEOS
CREATE TABLE videos (
    video_id    SERIAL PRIMARY KEY,
    vehicle_id  INT NOT NULL REFERENCES vehicles(vehicle_id),
    file_name   VARCHAR(255),
    file_path   TEXT,
    start_time  TIMESTAMPTZ,
    end_time    TIMESTAMPTZ
);

-- VIDEO_FRAMES
CREATE TABLE video_frames (
    frame_id          SERIAL PRIMARY KEY,
    video_id          INT NOT NULL REFERENCES videos(video_id),
    frame_number      INT,
    frame_timestamp_ms INT
);


-- EVENTS
CREATE TABLE events (
    event_id         VARCHAR(255) PRIMARY KEY,
    frame_id         INT NOT NULL REFERENCES video_frames(frame_id),
    event_name       VARCHAR(255),
    event_time_logged TIMESTAMP
);
