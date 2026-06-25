import React, { useEffect, useMemo, useState } from "react";
import {
  Bell,
  Clock,
  Compass,
  Flame,
  Gamepad2,
  History,
  Home,
  Menu,
  Mic,
  MousePointerClick,
  PlaySquare,
  Search,
  UserCircle,
  Video,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";
const RECOMMENDER_MODEL = import.meta.env.VITE_RECOMMENDER_MODEL ?? "hybrid";
const RECOMMENDATION_COUNT = 60;
const USER_TYPES = ["generalist", "specialist", "trend_follower"];
const FALLBACK_THUMBNAILS = {
  TECH: "https://i.ytimg.com/vi/0MHkepHN4uM/mqdefault.jpg",
  Chess: "https://i.ytimg.com/vi/0baCL9wwJTA/mqdefault.jpg",
  Fitness: "https://i.ytimg.com/vi/0he74WIcuDA/mqdefault.jpg",
  "Math-Science": "https://i.ytimg.com/vi/WUvTyaaNkzM/mqdefault.jpg",
  Cooking: "https://i.ytimg.com/vi/XqXgOFpr2Z4/mqdefault.jpg",
};

function App() {
  const [users, setUsers] = useState([]);
  const [selectedType, setSelectedType] = useState("generalist");
  const [selectedUserId, setSelectedUserId] = useState("");
  const [userDetail, setUserDetail] = useState(null);
  const [recommendations, setRecommendations] = useState([]);
  const [trendingVideos, setTrendingVideos] = useState([]);
  const [activeTopic, setActiveTopic] = useState("All");
  const [activeView, setActiveView] = useState("home");
  const [loading, setLoading] = useState(true);
  const [trendingLoading, setTrendingLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchJson("/users")
      .then((payload) => {
        const loadedUsers = payload.items ?? [];
        setUsers(loadedUsers);
        const first = loadedUsers.find((user) => user.user_type === selectedType) ?? loadedUsers[0];
        setSelectedType(first?.user_type ?? "generalist");
        setSelectedUserId(first?.user_id ?? "");
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!selectedUserId) return;
    setLoading(true);
    setActiveTopic("All");
    Promise.all([
      fetchJson(`/users/${selectedUserId}`),
      fetchJson(`/recommend/${selectedUserId}?k=${RECOMMENDATION_COUNT}&model_name=${RECOMMENDER_MODEL}`),
    ])
      .then(([detail, recs]) => {
        setUserDetail(detail);
        setRecommendations(recs.items ?? []);
        setError("");
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [selectedUserId]);

  useEffect(() => {
    if (activeView !== "trending" || trendingVideos.length) return;
    setTrendingLoading(true);
    fetchJson(`/trending?k=${RECOMMENDATION_COUNT}`)
      .then((payload) => {
        setTrendingVideos(payload.items ?? []);
        setError("");
      })
      .catch((err) => setError(err.message))
      .finally(() => setTrendingLoading(false));
  }, [activeView, trendingVideos.length]);

  const usersForType = useMemo(
    () => users.filter((user) => user.user_type === selectedType),
    [selectedType, users],
  );

  const topics = useMemo(() => {
    const names = new Set(["All"]);
    recommendations.forEach((video) => names.add(video.topic));
    return Array.from(names);
  }, [recommendations]);

  const filteredRecommendations = useMemo(() => {
    if (activeTopic === "All") return recommendations;
    return recommendations.filter((video) => video.topic === activeTopic);
  }, [activeTopic, recommendations]);

  useEffect(() => {
    if (!topics.includes(activeTopic)) setActiveTopic("All");
  }, [activeTopic, topics]);

  const user = userDetail?.user;
  const userIdLabel = formatUserId(user?.user_id);
  const interests = useMemo(() => topicInterests(user), [user]);
  const fullHistory = userDetail?.recent_history ?? [];

  function switchType(type) {
    setSelectedType(type);
    const firstOfType = users.find((item) => item.user_type === type);
    if (firstOfType) setSelectedUserId(firstOfType.user_id);
  }

  return (
    <div className="app-shell">
      <TopBar user={user} />
      <div className="page">
        <Sidebar activeView={activeView} setActiveView={setActiveView} />
        <main className="home">
          {activeView === "home" && (
            <div className="chips" aria-label="Recommendation topics">
              {topics.map((topic) => (
                <button
                  className={topic === activeTopic ? "chip active" : "chip"}
                  key={topic}
                  onClick={() => setActiveTopic(topic)}
                >
                  {topic}
                </button>
              ))}
            </div>
          )}

          <section className="user-stage">
            <div className="switcher">
              <div className="segment" aria-label="User type">
                {USER_TYPES.map((type) => (
                  <button
                    key={type}
                    className={type === selectedType ? "selected" : ""}
                    onClick={() => switchType(type)}
                  >
                    {formatType(type)}
                  </button>
                ))}
              </div>
              <select
                value={selectedUserId}
                onChange={(event) => setSelectedUserId(event.target.value)}
                aria-label="Selected user"
              >
                {usersForType.map((item) => (
                  <option value={item.user_id} key={item.user_id}>
                    {item.user_id} | {item.primary_topic}
                  </option>
                ))}
              </select>
            </div>

            <div className="profile-card">
              <div className="avatar">{userIdLabel ? userIdLabel.slice(-2) : "--"}</div>
              <div>
                <h1>{userIdLabel || "Loading"}</h1>
                <p>
                  {formatType(user?.user_type)} | {user?.watcher_type ?? ""} |{" "}
                  {user?.primary_topic ?? ""}
                </p>
              </div>
            </div>

            <div className="history-card">
              <div className="panel-title">
                <History size={18} />
                <span>Recent History</span>
              </div>
              <div className="history-list">
                {fullHistory.slice(-6).reverse().map((item) => (
                  <article key={`${item.session_id}-${item.timestamp}`} className="history-item">
                    <img src={item.thumbnail_url || thumbnailFallback(item)} alt="" />
                    <div>
                      <strong>{item.title}</strong>
                      <span>{item.topic} | {Math.round(item.watch_fraction * 100)}%</span>
                    </div>
                  </article>
                ))}
              </div>
            </div>

            <div className="interest-card">
              <div className="panel-title">
                <Compass size={18} />
                <span>Topics</span>
              </div>
              <div className="interest-bars">
                {interests.map((item) => (
                  <div className="interest-row" key={item.topic}>
                    <div>
                      <span>{item.topic}</span>
                      <em>{item.percent}%</em>
                    </div>
                    <div className="bar">
                      <span style={{ width: `${item.percent}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {error && <div className="error">{error}</div>}

          {activeView === "history" ? (
            <HistoryView history={fullHistory} />
          ) : activeView === "trending" ? (
            <VideoGrid videos={trendingVideos} loading={trendingLoading} emptyText="No trending videos yet." />
          ) : (
            <VideoGrid
              videos={filteredRecommendations}
              loading={loading}
              emptyText="No recommendations for this topic."
            />
          )}
        </main>
      </div>
    </div>
  );
}

function TopBar({ user }) {
  return (
    <header className="topbar">
      <div className="brand">
        <button className="icon-button" aria-label="Menu">
          <Menu size={22} />
        </button>
        <div className="logo">
          <span className="logo-play" aria-hidden="true" />
          <strong>MiniTube</strong>
        </div>
      </div>
      <div className="search-box">
        <input value={user?.primary_topic ? `${user.primary_topic} recommendations` : ""} readOnly />
        <button aria-label="Search">
          <Search size={20} />
        </button>
        <button className="mic" aria-label="Voice search">
          <Mic size={18} />
        </button>
      </div>
      <div className="actions">
        <button className="icon-button" aria-label="Create">
          <Video size={21} />
        </button>
        <button className="icon-button" aria-label="Notifications">
          <Bell size={21} />
        </button>
        <button className="user-pill" aria-label="Current user">
          <UserCircle size={22} />
          <span>{formatUserId(user?.user_id) || "User"}</span>
        </button>
      </div>
    </header>
  );
}

function Sidebar({ activeView, setActiveView }) {
  const items = [
    [Home, "Home", "home"],
    [Flame, "Trending", "trending"],
    [PlaySquare, "Subscriptions", null],
    [History, "History", "history"],
    [Gamepad2, "Chess", null],
  ];
  return (
    <aside className="sidebar">
      {items.map(([Icon, label, view]) => (
        <button
          key={label}
          className={view && activeView === view ? "active" : ""}
          onClick={() => view && setActiveView(view)}
        >
          <Icon size={21} />
          <span>{label}</span>
        </button>
      ))}
    </aside>
  );
}

function VideoCard({ video }) {
  const avgWatchSec = Math.round(video.watch_score * video.duration_sec);
  const clickPrediction =
    video.click_score >= 0.62
      ? { text: "Will click", cls: "pred-like" }
      : video.click_score < 0.42
        ? { text: "Lower click", cls: "pred-skip" }
        : { text: "Maybe click", cls: "" };

  return (
    <article className="video-card">
      <div className="thumb-wrap">
        <img src={video.thumbnail_url || thumbnailFallback(video)} alt={video.title} />
        <span>{formatDuration(video.duration_sec)}</span>
      </div>
      <div className="video-meta">
        <div className="channel-avatar">{video.channel_name?.slice(0, 1) ?? "M"}</div>
        <div>
          <h2>{video.title}</h2>
          <p>{video.channel_name}</p>
          <p>{formatViews(video.view_count)} views</p>
          <div className="pred-row">
            <span className="pred-stat">
              <MousePointerClick size={14} aria-hidden="true" />
              {Math.round(video.click_score * 100)}%
            </span>
            <span className="pred-stat">
              <Clock size={14} aria-hidden="true" />
              {formatDuration(avgWatchSec)}
            </span>
            <span className={`pred-stat ${clickPrediction.cls}`}>
              {clickPrediction.text}
            </span>
          </div>
          <div className="score-line">
            <span style={{ width: `${Math.round(video.watch_score * 100)}%` }} />
          </div>
        </div>
      </div>
    </article>
  );
}

function VideoGrid({ videos, loading, emptyText }) {
  return (
    <section className="feed" aria-busy={loading}>
      {loading ? (
        Array.from({ length: 12 }).map((_, index) => <VideoSkeleton key={index} />)
      ) : videos.length ? (
        videos.map((video) => <VideoCard key={video.video_id} video={video} />)
      ) : (
        <div className="empty-feed">{emptyText}</div>
      )}
    </section>
  );
}

function HistoryView({ history }) {
  if (!history.length) {
    return (
      <div className="empty-feed" style={{ marginTop: 24 }}>
        No watch history for this user yet.
      </div>
    );
  }
  return (
    <section>
      <div className="history-view-header">
        <History size={20} />
        <h2>Watch History</h2>
        <span className="history-count">{history.length} videos</span>
      </div>
      <div className="feed">
        {history.map((item, i) => (
          <article key={`${item.video_id}-${i}`} className="video-card">
            <div className="thumb-wrap">
              <img src={item.thumbnail_url || thumbnailFallback(item)} alt={item.title} />
            </div>
            <div className="video-meta">
              <div className="channel-avatar">{item.topic?.slice(0, 1) ?? "?"}</div>
              <div>
                <h2>{item.title}</h2>
                <p>{item.topic}</p>
                <p>Watched {Math.round(item.watch_fraction * 100)}%</p>
                <div className="score-line">
                  <span style={{ width: `${Math.round(item.watch_fraction * 100)}%` }} />
                </div>
              </div>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}

function VideoSkeleton() {
  return (
    <div className="video-card skeleton">
      <div className="thumb-wrap" />
      <div className="video-meta">
        <div className="channel-avatar" />
        <div>
          <h2 />
          <p />
          <p />
        </div>
      </div>
    </div>
  );
}

async function fetchJson(path) {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  return response.json();
}

function topicInterests(user) {
  if (!user) return [];
  const raw = Object.entries(user)
    .filter(([key]) => key.startsWith("pref_"))
    .map(([key, value]) => ({
      topic: key.replace("pref_", ""),
      rawValue: Number(value ?? 0),
    }))
    .filter((item) => Number.isFinite(item.rawValue));
  const total = raw.reduce((sum, item) => sum + Math.max(item.rawValue, 0), 0);
  if (total <= 0) {
    return raw.map((item) => ({ topic: item.topic, value: 0, percent: 0 }));
  }

  const normalized = raw.map((item) => {
    const exact = (Math.max(item.rawValue, 0) / total) * 100;
    return {
      topic: item.topic,
      exact,
      percent: Math.floor(exact),
    };
  });
  let remainder = 100 - normalized.reduce((sum, item) => sum + item.percent, 0);
  [...normalized]
    .sort((a, b) => (b.exact - b.percent) - (a.exact - a.percent))
    .forEach((item) => {
      if (remainder > 0) {
        item.percent += 1;
        remainder -= 1;
      }
    });
  return normalized
    .map(({ topic, percent }) => ({ topic, percent, value: percent / 100 }))
    .sort((a, b) => b.percent - a.percent);
}

function formatType(value = "") {
  return value.replace("_", " ").replace(/\b\w/g, (char) => char.toUpperCase());
}

function formatUserId(value) {
  return value == null ? "" : String(value);
}

function formatViews(value) {
  const count = Number(value ?? 0);
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
  if (count >= 1_000) return `${Math.round(count / 1_000)}K`;
  return String(count);
}

function formatDuration(seconds) {
  const total = Number(seconds ?? 0);
  const minutes = Math.floor(total / 60);
  const secs = Math.floor(total % 60);
  if (minutes >= 60) {
    const hours = Math.floor(minutes / 60);
    return `${hours}:${String(minutes % 60).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${minutes}:${String(secs).padStart(2, "0")}`;
}

function thumbnailFallback(video = {}) {
  return FALLBACK_THUMBNAILS[video.topic] ?? FALLBACK_THUMBNAILS.TECH;
}

export default App;
