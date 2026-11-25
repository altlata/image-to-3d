import { ApiStatus } from "./components/ApiStatus";
import { Generator } from "./pages/Generator";

export function App() {
  return (
    <div className="app">
      <header className="app__header">
        <h1>Image-to-3D</h1>
        <ApiStatus />
      </header>
      <main>
        <Generator />
      </main>
    </div>
  );
}
