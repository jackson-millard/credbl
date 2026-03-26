import { Navigate, Route, Routes } from "react-router-dom";
import AskPage from "./pages/AskPage";
import UploadPage from "./pages/UploadPage";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<UploadPage />} />
      <Route path="/ask" element={<AskPage />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
