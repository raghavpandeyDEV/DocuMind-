import { createRoot } from "react-dom/client";
import App from "./App";
import UserContextProvider from "./Contexts/userContextProvider";

createRoot(document.getElementById("root")).render(
  <UserContextProvider>
    <App />
  </UserContextProvider>
);
