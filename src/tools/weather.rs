//! `weather` tool: current conditions and forecast from Open-Meteo (no API key).

use std::cell::RefCell;
use std::time::Duration;

use jiff::Timestamp;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use url::Url;

use super::apps::clean;
use super::{Tier, Tool, ToolCtx, ToolError, ToolFuture, ToolOutput, args_schema};
use crate::config::Units;

/// Wall-clock limit per HTTP call.
const TIMEOUT: Duration = Duration::from_secs(4);
/// How long a fetched forecast stays fresh.
const TTL_SECS: i64 = 600;
/// Most forecasts kept; the oldest is dropped first.
const CACHE_MAX: usize = 32;
const DEFAULT_DAYS: u8 = 3;
const MAX_DAYS: u8 = 7;

/// WMO weather interpretation codes as spoken words.
const WMO: &[(u8, &str)] = &[
    (0, "clear"),
    (1, "mostly clear"),
    (2, "partly cloudy"),
    (3, "overcast"),
    (45, "fog"),
    (48, "freezing fog"),
    (51, "light drizzle"),
    (53, "drizzle"),
    (55, "heavy drizzle"),
    (56, "light freezing drizzle"),
    (57, "freezing drizzle"),
    (61, "light rain"),
    (63, "rain"),
    (65, "heavy rain"),
    (66, "light freezing rain"),
    (67, "freezing rain"),
    (71, "light snow"),
    (73, "snow"),
    (75, "heavy snow"),
    (77, "snow grains"),
    (80, "light showers"),
    (81, "showers"),
    (82, "heavy showers"),
    (85, "light snow showers"),
    (86, "heavy snow showers"),
    (95, "thunderstorm"),
    (96, "thunderstorm with hail"),
    (99, "severe thunderstorm with hail"),
];

fn words(code: Option<f64>) -> &'static str {
    // Codes are small integers; anything else is unknown.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let code = code.filter(|c| (0.0..=255.0).contains(c)).map(|c| c as u8);
    WMO.iter()
        .find(|(c, _)| Some(*c) == code)
        .map_or("unsettled", |(_, w)| w)
}

// Plain comments on variants: doc comments would make schemars emit `oneOf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    // Current conditions plus today's range.
    Now,
    // One line per day; takes `days`.
    Forecast,
}

/// Flat arguments as the model sends them.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    /// now: current conditions; forecast: the coming days.
    action: Action,
    /// City or place name; omit for the user's own location.
    place: Option<String>,
    /// For action=forecast: number of days (default 3).
    #[schemars(range(min = 1, max = 7))]
    days: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Call {
    Now,
    Forecast(u8),
}

impl Args {
    fn validate(self) -> Result<(Call, Option<String>), ToolError> {
        let bad = |m: &str| ToolError::BadArgs(m.into());
        let place = match self.place.as_deref().map(clean) {
            Some(p) if p.is_empty() => return Err(bad("`place` is empty")),
            p => p,
        };
        let call = match (self.action, self.days) {
            (Action::Now, Some(_)) => return Err(bad("`days` is only for action=forecast")),
            (Action::Now, None) => Call::Now,
            (Action::Forecast, d) => match d.unwrap_or(DEFAULT_DAYS) {
                d @ 1..=MAX_DAYS => Call::Forecast(d),
                _ => return Err(bad("`days` must be 1 to 7")),
            },
        };
        Ok((call, place))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Geo {
    lat: f64,
    lon: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct Current {
    temperature_2m: f64,
    apparent_temperature: f64,
    weather_code: Option<f64>,
    wind_speed_10m: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct Daily {
    time: Vec<String>,
    temperature_2m_max: Vec<Option<f64>>,
    temperature_2m_min: Vec<Option<f64>>,
    #[serde(default)]
    precipitation_probability_max: Vec<Option<f64>>,
    #[serde(default)]
    weather_code: Vec<Option<f64>>,
}

/// Parsed forecast response.
#[derive(Debug, Clone, Deserialize)]
struct Forecast {
    current: Current,
    daily: Daily,
}

/// (lat bits, lon bits, action, days)
type Key = (u64, u64, &'static str, u8);

/// The weather tool.
#[derive(Debug, Default)]
pub struct Weather {
    cache: RefCell<Vec<(Key, Timestamp, Forecast)>>,
    /// Config-name geocoding, kept for the process lifetime.
    home: RefCell<Option<(String, Geo)>>,
}

#[derive(Debug, Deserialize)]
struct GeoResponse {
    #[serde(default)]
    results: Vec<GeoHit>,
}

#[derive(Debug, Deserialize)]
struct GeoHit {
    name: String,
    country: Option<String>,
    latitude: f64,
    longitude: f64,
}

/// Rounds to a whole number for speech.
fn whole(x: f64) -> i64 {
    // Weather values are tiny; saturating conversion is fine.
    #[allow(clippy::cast_possible_truncation)]
    let n = x.round() as i64;
    n
}

/// `base` with `/v1/<what>` appended.
fn endpoint(base: &Url, what: &str) -> Result<Url, ToolError> {
    let mut u = base.clone();
    u.path_segments_mut()
        .map_err(|()| ToolError::Unavailable("weather".into()))?
        .pop_if_empty()
        .extend(["v1", what]);
    Ok(u)
}

/// GETs `url` and parses the JSON body; every failure is speakable.
async fn fetch<T: serde::de::DeserializeOwned>(ctx: &ToolCtx, url: Url) -> Result<T, ToolError> {
    let fail = |e: &reqwest::Error| {
        tracing::debug!(error = %e, "weather request failed");
        if e.is_timeout() {
            ToolError::Timeout
        } else {
            ToolError::Unavailable("weather".into())
        }
    };
    let resp = ctx
        .http
        .get(url)
        .timeout(TIMEOUT)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| fail(&e))?;
    resp.json().await.map_err(|e| fail(&e))
}

async fn geocode(ctx: &ToolCtx, place: &str) -> Result<(String, Geo), ToolError> {
    let mut url = endpoint(&ctx.endpoints.geocoding, "search")?;
    url.query_pairs_mut()
        .append_pair("name", place)
        .append_pair("count", "1")
        .append_pair("format", "json");
    let hit = fetch::<GeoResponse>(ctx, url)
        .await?
        .results
        .into_iter()
        .next()
        .ok_or_else(|| ToolError::NotFound(format!("a place called {place}")))?;
    let name = match hit.country.as_deref().map(clean) {
        Some(c) if !c.is_empty() => format!("{}, {c}", clean(&hit.name)),
        _ => clean(&hit.name),
    };
    let geo = Geo {
        lat: hit.latitude,
        lon: hit.longitude,
    };
    Ok((name, geo))
}

impl Weather {
    /// Resolves where to look: `place`, else configured coordinates, else the configured name.
    async fn locate(&self, place: Option<&str>, ctx: &ToolCtx) -> Result<(String, Geo), ToolError> {
        if let Some(p) = place {
            return geocode(ctx, p).await;
        }
        let loc = &ctx.config.location;
        let name = loc.name.as_deref().map(clean).filter(|n| !n.is_empty());
        if let (Some(lat), Some(lon)) = (loc.lat, loc.lon) {
            return Ok((name.unwrap_or_else(|| "Here".into()), Geo { lat, lon }));
        }
        let name = name.ok_or(ToolError::NoLocation)?;
        let known = self
            .home
            .borrow()
            .as_ref()
            .filter(|(n, _)| *n == name)
            .map(|(_, g)| *g);
        if let Some(g) = known {
            return Ok((name, g));
        }
        let (_, geo) = geocode(ctx, &name).await?;
        *self.home.borrow_mut() = Some((name.clone(), geo));
        Ok((name, geo))
    }

    /// Fresh cached forecast for `key`, or a fetched one (stored).
    async fn forecast(&self, geo: Geo, call: Call, ctx: &ToolCtx) -> Result<Forecast, ToolError> {
        let (action, days) = match call {
            Call::Now => ("now", 1),
            Call::Forecast(d) => ("forecast", d),
        };
        let key: Key = (geo.lat.to_bits(), geo.lon.to_bits(), action, days);
        let now = (ctx.clock)().timestamp();
        let fresh = |t: Timestamp| now.duration_since(t).as_secs() < TTL_SECS;
        let hit = self
            .cache
            .borrow()
            .iter()
            .find(|(k, t, _)| *k == key && fresh(*t))
            .map(|(_, _, f)| f.clone());
        if let Some(f) = hit {
            return Ok(f);
        }
        let mut url = endpoint(&ctx.endpoints.open_meteo, "forecast")?;
        {
            let mut q = url.query_pairs_mut();
            q.append_pair("latitude", &geo.lat.to_string())
                .append_pair("longitude", &geo.lon.to_string())
                .append_pair("timezone", "auto")
                .append_pair(
                    "current",
                    "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                )
                .append_pair(
                    "daily",
                    "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                )
                .append_pair("forecast_days", &days.to_string());
            if ctx.config.profile.units == Units::Imperial {
                q.append_pair("temperature_unit", "fahrenheit")
                    .append_pair("wind_speed_unit", "mph")
                    .append_pair("precipitation_unit", "inch");
            }
        }
        let f: Forecast = fetch(ctx, url).await?;
        let mut cache = self.cache.borrow_mut();
        cache.retain(|(k, t, _)| *k != key && fresh(*t));
        if cache.len() >= CACHE_MAX {
            cache.remove(0);
        }
        cache.push((key, now, f.clone()));
        Ok(f)
    }
}

/// Compact text for the model.
fn render(name: &str, call: Call, fc: &Forecast, units: Units) -> String {
    let (t, w) = match units {
        Units::Metric => ("°C", "km/h"),
        Units::Imperial => ("°F", "mph"),
    };
    let d = &fc.daily;
    let at = |v: &[Option<f64>], i: usize| v.get(i).copied().flatten();
    let rain = |i: usize| at(&d.precipitation_probability_max, i).map(whole);
    let range = |i: usize| match (at(&d.temperature_2m_min, i), at(&d.temperature_2m_max, i)) {
        (Some(lo), Some(hi)) => Some(format!("{}-{}{t}", whole(lo), whole(hi))),
        _ => None,
    };
    match call {
        Call::Now => {
            let c = &fc.current;
            let mut line = format!(
                "{name} now: {}{t}, feels {}{t}, {}, wind {} {w}.",
                whole(c.temperature_2m),
                whole(c.apparent_temperature),
                words(c.weather_code),
                whole(c.wind_speed_10m),
            );
            let today = [
                range(0).map(|r| format!("Today {r}")),
                rain(0).map(|p| format!("rain {p}%")),
            ];
            let today: Vec<_> = today.into_iter().flatten().collect();
            if !today.is_empty() {
                line = format!("{line} {}.", today.join(", "));
            }
            line
        }
        Call::Forecast(_) => {
            let mut lines = vec![format!("{name} forecast:")];
            for (i, date) in d.time.iter().enumerate() {
                let day = date
                    .parse::<jiff::civil::Date>()
                    .map_or_else(|_| date.clone(), |dt| dt.strftime("%A").to_string());
                let parts = [
                    range(i),
                    Some(words(d.weather_code.get(i).copied().flatten()).to_string()),
                    rain(i).map(|p| format!("rain {p}%")),
                ];
                let parts: Vec<_> = parts.into_iter().flatten().collect();
                lines.push(format!("{day}: {}.", parts.join(", ")));
            }
            lines.join("\n")
        }
    }
}

impl Tool for Weather {
    fn name(&self) -> &'static str {
        "weather"
    }

    fn description(&self) -> &'static str {
        "Current weather and a short forecast for the user's location or a named place."
    }

    fn capability(&self) -> &'static str {
        "check the current weather and forecast here or anywhere else"
    }

    fn schema(&self) -> Value {
        args_schema::<Args>()
    }

    fn actions(&self) -> &'static [&'static str] {
        &["now", "forecast"]
    }

    fn tier(&self, action: &str) -> Option<Tier> {
        self.actions().contains(&action).then_some(Tier::Read)
    }

    fn label(&self, _: &Value) -> String {
        "Checking the weather".into()
    }

    fn call<'a>(&'a self, args: Value, ctx: &'a ToolCtx) -> ToolFuture<'a> {
        Box::pin(async move {
            let args: Args =
                serde_json::from_value(args).map_err(|e| ToolError::BadArgs(e.to_string()))?;
            let (call, place) = args.validate()?;
            let (name, geo) = self.locate(place.as_deref(), ctx).await?;
            let f = self.forecast(geo, call, ctx).await?;
            Ok(ToolOutput {
                text: render(&name, call, &f, ctx.config.profile.units),
                ..ToolOutput::default()
            })
        })
    }
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)]
mod tests {
    use super::*;
    use crate::config::{Config, Location, Paths, Profile};
    use crate::tools::FakeRunner;
    use axum::Router;
    use axum::extract::{Query, State};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use axum::routing::get;
    use serde_json::json;
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};

    type Query_ = HashMap<String, String>;

    #[derive(Default)]
    struct Fake {
        reqs: Mutex<Vec<(String, Query_)>>,
        fail: Mutex<bool>,
    }

    fn forecast_json() -> Value {
        json!({
            "current": {"temperature_2m": 14.2, "apparent_temperature": 12.1,
                        "weather_code": 61, "wind_speed_10m": 18.3},
            "daily": {
                "time": ["2026-12-10", "2026-12-11", "2026-12-12"],
                "temperature_2m_max": [15.4, 13.0, 17.6],
                "temperature_2m_min": [10.6, 9.2, 8.0],
                "precipitation_probability_max": [80, 20, 0],
                "weather_code": [61, 3, 0],
            }
        })
    }

    async fn forecast(State(f): State<Arc<Fake>>, Query(q): Query<Query_>) -> Response {
        f.reqs.lock().unwrap().push(("forecast".into(), q));
        if *f.fail.lock().unwrap() {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
        axum::Json(forecast_json()).into_response()
    }

    async fn search(State(f): State<Arc<Fake>>, Query(q): Query<Query_>) -> Response {
        f.reqs.lock().unwrap().push(("search".into(), q.clone()));
        let hit = match q.get("name").map(String::as_str) {
            Some("Tokyo") => Some(("Tokyo", "Japan", 35.68, 139.69)),
            Some("Zürich") => Some(("Zürich", "Switzerland", 47.37, 8.54)),
            Some("Lisbon") => Some(("Lisbon", "Portugal", 38.72, -9.14)),
            _ => None,
        };
        match hit {
            Some((n, c, la, lo)) => axum::Json(json!({"results": [
                {"name": n, "country": c, "latitude": la, "longitude": lo}]}))
            .into_response(),
            None => axum::Json(json!({"generationtime_ms": 0.1})).into_response(),
        }
    }

    async fn serve() -> (Arc<Fake>, Url) {
        let fake = Arc::new(Fake::default());
        let app = Router::new()
            .route("/v1/forecast", get(forecast))
            .route("/v1/search", get(search))
            .with_state(fake.clone());
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = Url::parse(&format!("http://{}", l.local_addr().unwrap())).unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        (fake, url)
    }

    fn ctx(base: &Url, loc: Location) -> ToolCtx {
        let paths = Paths {
            config: "/c".into(),
            state: "/s".into(),
            cache: "/k".into(),
            runtime: "/r".into(),
        };
        let config = Config {
            location: loc,
            ..Config::default()
        };
        let mut c = ToolCtx::new(Rc::new(FakeRunner::new()), Rc::new(config), Rc::new(paths))
            .unwrap()
            .with_fixed_clock("2026-12-10T09:00:00[UTC]".parse().unwrap());
        c.endpoints.open_meteo = base.clone();
        c.endpoints.geocoding = base.clone();
        c
    }

    fn lisbon() -> Location {
        Location {
            name: Some("Lisbon".into()),
            lat: Some(38.72),
            lon: Some(-9.14),
        }
    }

    async fn go(w: &Weather, c: &ToolCtx, args: Value) -> Result<String, ToolError> {
        w.call(args, c).await.map(|o| o.text)
    }

    fn count(f: &Fake, kind: &str) -> usize {
        f.reqs
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.0 == kind)
            .count()
    }

    #[tokio::test]
    async fn now_renders_the_line() {
        let (f, u) = serve().await;
        let t = go(
            &Weather::default(),
            &ctx(&u, lisbon()),
            json!({"action":"now"}),
        )
        .await
        .unwrap();
        assert_eq!(
            t,
            "Lisbon now: 14°C, feels 12°C, light rain, wind 18 km/h. Today 11-15°C, rain 80%."
        );
        let (kind, q) = f.reqs.lock().unwrap()[0].clone();
        assert_eq!(kind, "forecast");
        assert_eq!(q["latitude"], "38.72");
        assert_eq!(q["longitude"], "-9.14");
        assert_eq!(q["timezone"], "auto");
        assert_eq!(q["forecast_days"], "1");
        assert_eq!(
            q["current"],
            "temperature_2m,apparent_temperature,weather_code,wind_speed_10m"
        );
        assert_eq!(
            q["daily"],
            "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code"
        );
        for k in ["temperature_unit", "wind_speed_unit", "precipitation_unit"] {
            assert!(!q.contains_key(k), "{k}");
        }
    }

    #[tokio::test]
    async fn imperial_profile_asks_and_renders_imperial() {
        let (f, u) = serve().await;
        let mut c = ctx(&u, lisbon());
        c.config = Rc::new(Config {
            location: lisbon(),
            profile: Profile {
                units: Units::Imperial,
                ..Profile::default()
            },
            ..Config::default()
        });
        let w = Weather::default();
        let t = go(&w, &c, json!({"action":"now"})).await.unwrap();
        assert_eq!(
            t,
            "Lisbon now: 14°F, feels 12°F, light rain, wind 18 mph. Today 11-15°F, rain 80%."
        );
        let q = f.reqs.lock().unwrap()[0].1.clone();
        assert_eq!(q["temperature_unit"], "fahrenheit");
        assert_eq!(q["wind_speed_unit"], "mph");
        assert_eq!(q["precipitation_unit"], "inch");
        let t = go(&w, &c, json!({"action":"forecast","days":3}))
            .await
            .unwrap();
        assert!(
            t.contains("Thursday: 11-15°F, light rain") && !t.contains("°C"),
            "{t}"
        );
    }

    #[tokio::test]
    async fn place_geocodes_first_and_names_the_result() {
        let (f, u) = serve().await;
        let t = go(
            &Weather::default(),
            &ctx(&u, Location::default()),
            json!({"action":"now","place":"Tokyo"}),
        )
        .await
        .unwrap();
        assert!(t.starts_with("Tokyo, Japan now: 14°C"), "{t}");
        let r = f.reqs.lock().unwrap().clone();
        assert_eq!(r[0].0, "search");
        assert_eq!(r[0].1["name"], "Tokyo");
        assert_eq!(r[0].1["count"], "1");
        assert_eq!(r[0].1["format"], "json");
        assert_eq!(r[1].0, "forecast");
        assert_eq!(r[1].1["latitude"], "35.68");
        assert_eq!(r[1].1["longitude"], "139.69");
    }

    #[tokio::test]
    async fn place_is_url_encoded() {
        let (f, u) = serve().await;
        let t = go(
            &Weather::default(),
            &ctx(&u, lisbon()),
            json!({"action":"now","place":"  Zürich "}),
        )
        .await
        .unwrap();
        assert!(t.starts_with("Zürich, Switzerland now:"), "{t}");
        assert_eq!(f.reqs.lock().unwrap()[0].1["name"], "Zürich");
    }

    #[tokio::test]
    async fn unknown_place_is_not_found() {
        let (_f, u) = serve().await;
        let e = go(
            &Weather::default(),
            &ctx(&u, lisbon()),
            json!({"action":"now","place":"Xyzzyville"}),
        )
        .await
        .unwrap_err();
        assert_eq!(e, ToolError::NotFound("a place called Xyzzyville".into()));
    }

    #[tokio::test]
    async fn config_name_without_coords_is_geocoded_once() {
        let (f, u) = serve().await;
        let loc = Location {
            name: Some("Lisbon".into()),
            ..Location::default()
        };
        let c = ctx(&u, loc);
        let w = Weather::default();
        go(&w, &c, json!({"action":"now"})).await.unwrap();
        go(&w, &c, json!({"action":"forecast","days":2}))
            .await
            .unwrap();
        assert_eq!(count(&f, "search"), 1);
        assert_eq!(count(&f, "forecast"), 2);
    }

    #[tokio::test]
    async fn no_location_is_speakable() {
        let (f, u) = serve().await;
        let e = go(
            &Weather::default(),
            &ctx(&u, Location::default()),
            json!({"action":"now"}),
        )
        .await
        .unwrap_err();
        assert_eq!(e, ToolError::NoLocation);
        assert_eq!(
            e.to_string(),
            "Where are you? Set a location in mono's config."
        );
        assert!(f.reqs.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn forecast_lines_per_day() {
        let (f, u) = serve().await;
        let t = go(
            &Weather::default(),
            &ctx(&u, lisbon()),
            json!({"action":"forecast","days":3}),
        )
        .await
        .unwrap();
        assert_eq!(
            t,
            "Lisbon forecast:\n\
             Thursday: 11-15°C, light rain, rain 80%.\n\
             Friday: 9-13°C, overcast, rain 20%.\n\
             Saturday: 8-18°C, clear, rain 0%."
        );
        assert_eq!(f.reqs.lock().unwrap()[0].1["forecast_days"], "3");
        // Default is 3 days.
        let (f, u) = serve().await;
        go(
            &Weather::default(),
            &ctx(&u, lisbon()),
            json!({"action":"forecast"}),
        )
        .await
        .unwrap();
        assert_eq!(f.reqs.lock().unwrap()[0].1["forecast_days"], "3");
    }

    #[tokio::test]
    async fn second_call_within_ten_minutes_is_cached() {
        let (f, u) = serve().await;
        let w = Weather::default();
        let c = ctx(&u, lisbon());
        let a = go(&w, &c, json!({"action":"now"})).await.unwrap();
        let b = go(&w, &c, json!({"action":"now"})).await.unwrap();
        assert_eq!(a, b);
        assert_eq!(count(&f, "forecast"), 1);
        // A different shape is a different entry.
        go(&w, &c, json!({"action":"forecast","days":2}))
            .await
            .unwrap();
        assert_eq!(count(&f, "forecast"), 2);
    }

    #[tokio::test]
    async fn expired_entry_refetches() {
        let (f, u) = serve().await;
        let w = Weather::default();
        let now = Rc::new(Cell::new(
            "2026-12-10T09:00:00Z".parse::<Timestamp>().unwrap(),
        ));
        let n = now.clone();
        let c = ctx(&u, lisbon())
            .with_clock(Rc::new(move || n.get().to_zoned(jiff::tz::TimeZone::UTC)));
        go(&w, &c, json!({"action":"now"})).await.unwrap();
        now.set(now.get() + Duration::from_secs(599));
        go(&w, &c, json!({"action":"now"})).await.unwrap();
        assert_eq!(count(&f, "forecast"), 1);
        now.set(now.get() + Duration::from_secs(2));
        go(&w, &c, json!({"action":"now"})).await.unwrap();
        assert_eq!(count(&f, "forecast"), 2);
    }

    #[tokio::test]
    async fn cache_is_bounded() {
        let (_f, u) = serve().await;
        let w = Weather::default();
        for i in 0..40 {
            let loc = Location {
                lat: Some(f64::from(i)),
                ..lisbon()
            };
            let c2 = ToolCtx {
                config: Rc::new(Config {
                    location: loc,
                    ..Config::default()
                }),
                ..ctx(&u, lisbon())
            };
            go(&w, &c2, json!({"action":"now"})).await.unwrap();
        }
        assert_eq!(w.cache.borrow().len(), CACHE_MAX);
    }

    #[tokio::test]
    async fn server_error_is_unavailable_and_not_cached() {
        let (f, u) = serve().await;
        *f.fail.lock().unwrap() = true;
        let w = Weather::default();
        let c = ctx(&u, lisbon());
        let e = go(&w, &c, json!({"action":"now"})).await.unwrap_err();
        assert_eq!(e, ToolError::Unavailable("weather".into()));
        assert_eq!(e.to_string(), "That isn't available right now.");
        *f.fail.lock().unwrap() = false;
        assert!(go(&w, &c, json!({"action":"now"})).await.is_ok());
    }

    #[tokio::test]
    async fn connection_refused_is_unavailable() {
        let (_f, u) = serve().await;
        let dead = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            Url::parse(&format!("http://{}", l.local_addr().unwrap())).unwrap()
        };
        let mut c = ctx(&u, lisbon());
        c.endpoints.open_meteo = dead;
        let e = go(&Weather::default(), &c, json!({"action":"now"}))
            .await
            .unwrap_err();
        assert_eq!(e, ToolError::Unavailable("weather".into()));
    }

    #[tokio::test]
    async fn bad_args() {
        let (f, u) = serve().await;
        let w = Weather::default();
        let c = ctx(&u, lisbon());
        for a in [
            json!({"action":"forecast","days":0}),
            json!({"action":"forecast","days":8}),
            json!({"action":"now","days":2}),
            json!({"action":"now","place":"  "}),
            json!({"action":"now","extra":1}),
            json!({"action":"sunny"}),
        ] {
            let e = go(&w, &c, a.clone()).await.unwrap_err();
            assert!(matches!(e, ToolError::BadArgs(_)), "{a}: {e:?}");
        }
        assert!(f.reqs.lock().unwrap().is_empty());
    }

    #[test]
    fn wmo_table_is_complete() {
        for code in [
            0, 1, 2, 3, 45, 48, 51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 71, 73, 75, 77, 80, 81, 82,
            85, 86, 95, 96, 99,
        ] {
            assert_ne!(words(Some(f64::from(code))), "unsettled", "{code}");
        }
        assert_eq!(words(Some(42.0)), "unsettled");
        assert_eq!(words(None), "unsettled");
    }

    #[test]
    fn metadata() {
        let w = Weather::default();
        assert_eq!(w.name(), "weather");
        assert_eq!(w.actions(), &["now", "forecast"]);
        assert_eq!(w.tier("now"), Some(Tier::Read));
        assert_eq!(w.tier("forecast"), Some(Tier::Read));
        assert_eq!(w.tier("nope"), None);
        assert_eq!(w.label(&json!({})), "Checking the weather");
        let s = w.schema().to_string();
        assert!(!s.contains("$ref") && s.contains("forecast"), "{s}");
    }
}
