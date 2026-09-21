/**
 * One line that answers "what am I looking at".
 *
 * The brief for this interface was that nothing should need a paragraph to
 * be understood. It also has to survive a stranger opening it cold, so there
 * is exactly one sentence, and then the numbers speak.
 */
export function Masthead() {
  return (
    <header className="masthead">
      <h1 className="wordmark">Marionette</h1>
      <p className="masthead__line">
        Webcam motion capture driving a Unitree H1 under real physics, entirely on device.
      </p>
    </header>
  );
}
