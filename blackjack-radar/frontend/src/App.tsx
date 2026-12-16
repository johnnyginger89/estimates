import { BrowserRouter, Link, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { Empty } from "./components/ui";
import { LiveProvider } from "./hooks/live";
import { useDesktopAlertBridge } from "./hooks/useDesktopNotifications";
import { Alerts } from "./pages/Alerts";
import { Analytics } from "./pages/Analytics";
import { Dashboard } from "./pages/Dashboard";
import { Paper } from "./pages/Paper";
import { Providers } from "./pages/Providers";
import { ScreenTables } from "./pages/ScreenTables";
import { Settings } from "./pages/Settings";
import { Simulator } from "./pages/Simulator";
import { TableDetail } from "./pages/TableDetail";

function Shell() {
  useDesktopAlertBridge();
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/table/:id" element={<TableDetail />} />
        <Route path="/analytics" element={<Analytics />} />
        <Route path="/simulator" element={<Simulator />} />
        <Route path="/paper" element={<Paper />} />
        <Route path="/alerts" element={<Alerts />} />
        <Route path="/settings" element={<Settings />} />
        <Route path="/providers" element={<Providers />} />
        <Route path="/screen" element={<ScreenTables />} />
        <Route
          path="*"
          element={
            <Empty>
              Page not found. <Link to="/" className="text-accent ml-1">Back to dashboard</Link>
            </Empty>
          }
        />
      </Routes>
    </Layout>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <LiveProvider>
        <Shell />
      </LiveProvider>
    </BrowserRouter>
  );
}
