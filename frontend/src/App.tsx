import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { useAuth } from "./auth";
import Admin from "./pages/Admin";
import Chat from "./pages/Chat";
import Jobs from "./pages/Jobs";
import Login from "./pages/Login";
import Saved from "./pages/Saved";

function Shell() {
  const { user, signOut } = useAuth();
  const link = ({ isActive }: { isActive: boolean }) => "nav-link" + (isActive ? " active" : "");
  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">CARE Jobs</div>
        <nav className="nav">
          <NavLink to="/" end className={link}>Trò chuyện</NavLink>
          <NavLink to="/jobs" className={link}>Tìm việc</NavLink>
          <NavLink to="/saved" className={link}>Đã lưu</NavLink>
          {user?.role === "admin" && <NavLink to="/admin" className={link}>Quản trị</NavLink>}
        </nav>
        <div className="userbox">
          <span className="muted">{user?.display_name}</span>
          <button className="btn ghost" onClick={signOut}>Đăng xuất</button>
        </div>
      </header>
      <main className="main">
        <Routes>
          <Route path="/" element={<Chat />} />
          <Route path="/c/:id" element={<Chat />} />
          <Route path="/jobs" element={<Jobs />} />
          <Route path="/saved" element={<Saved />} />
          <Route path="/admin" element={user?.role === "admin" ? <Admin /> : <Navigate to="/" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}

export default function App() {
  const { user, loading } = useAuth();
  if (loading) return <div className="center muted">Đang tải...</div>;
  return user ? <Shell /> : <Login />;
}
