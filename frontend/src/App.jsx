import React, { useEffect, useMemo, useState } from "react";
import {
  Bell,
  Compass,
  Flame,
  Gamepad2,
  History,
  Home,
  Menu,
  Mic,
  PlaySquare,
  Search,
  UserCircle,
  Video,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";
const USER_TYPES = ["generalist", "specialist", "trend_follower"];
const FALLBACK_THUMBNAILS = {
  Tech: "https://i.ytimg.com/vi/rfscVS0vtbw/hqdefault.jpg",
  Science: "https://i.ytimg.com/vi/aircAruvnKk/hqdefault.jpg",
  Gaming: "https://i.ytimg.com/vi/MmB9b5njVbA/hqdefault.jpg",
  Fitness: "https://i.ytimg.com/vi/ml6cT4AZdqI/hqdefault.jpg",
  Music: "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
  Education: "https://i.ytimg.com/vi/8mAITcNt710/hqdefault.jpg",
};

function App() {
  const [users, setUsers] = useState([]);
  const [selectedType, setSelectedType] = useState("generalist");
  const [selectedUserId, setSelectedUserId] = useState("");
  const [userDetail, setUserDetail] = useState(null);
  const [recommendations, setRecommendations] = useState([]);
  const [activeTopic, setActiveTopic] = useState("All");
  const [loading, setLoading] = useState(true);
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
    Promise.all([
      fetchJson(`/users/${selectedUserId}`),
      fetchJson(`/recommend/${selectedUserId}?k=24`),
    ])
      .then(([detail, recs]) => {
        setUserDetail(detail);
        setRecommendations(recs.items ?? []);
        setError("");
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [selectedUserId]);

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

  const user = userDetail?.user;
  const interests = useMemo(() => topicInterests(user), [user]);

  function switchType(type) {
    setSelectedType(type);
    const firstOfType = users.find((item) => item.user_type === type);
    if (firstOfType) setSelectedUserId(firstOfType.user_id);
  }

  return (
    <div className="app-shell">
      <TopBar user={user} />
      <div className="page">
        <Sidebar />
        <main className="home">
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
              <div className="avatar">{user?.user_id?.slice(-2) ?? "--"}</div>
              <div>
                <h1>{user?.user_id ?? "Loading"}</h1>
                <p>
                  {formatType(user?.user_type)} | {user?.watcher_type ?? ""} |{" "}
                  {user?.primary_topic ?? ""}
                </p>
              </div>
            </div>

            <div className="history-card">
              <div className="panel-title">
                <History size={18} />
                <span>History</span>
              </div>
              <div className="history-list">
                {(userDetail?.recent_history ?? []).slice(-6).reverse().map((item) => (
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
                      <span style={{ width: `${item.percent > 0 ? Math.max(item.percent, 4) : 0}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {error && <div className="error">{error}</div>}

          <section className="feed" aria-busy={loading}>
            {loading ? (
              Array.from({ length: 12 }).map((_, index) => <VideoSkeleton key={index} />)
            ) : filteredRecommendations.length ? (
              filteredRecommendations.map((video) => <VideoCard key={video.video_id} video={video} />)
            ) : (
              <div className="empty-feed">No recommendations for this topic.</div>
            )}
          </section>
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
          <span>{user?.user_id ?? "User"}</span>
        </button>
      </div>
    </header>
  );
}

function Sidebar() {
  const items = [
    [Home, "Home"],
    [Flame, "Trending"],
    [PlaySquare, "Subscriptions"],
    [History, "History"],
    [Gamepad2, "Gaming"],
  ];
  return (
    <aside className="sidebar">
      {items.map(([Icon, label], index) => (
        <button className={index === 0 ? "active" : ""} key={label}>
          <Icon size={21} />
          <span>{label}</span>
        </button>
      ))}
    </aside>
  );
}

function VideoCard({ video }) {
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
          <p>
            {formatViews(video.view_count)} views | click {Math.round(video.click_score * 100)}%
          </p>
          <div className="score-line">
            <span style={{ width: `${Math.round(video.watch_score * 100)}%` }} />
          </div>
        </div>
      </div>
    </article>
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
  return FALLBACK_THUMBNAILS[video.topic] ?? FALLBACK_THUMBNAILS.Education;
}

export default App;
