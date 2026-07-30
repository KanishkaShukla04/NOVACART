import Vortex from "./Vortex";

export default function Hero() {
  return (
    <section className="relative h-screen w-full overflow-hidden bg-black">

      {/* Background */}
      <div className="absolute inset-0 -z-10">
        <Vortex />
      </div>

      {/* Overlay to improve readability */}
      <div className="absolute inset-0 bg-black/30 z-0" />

      {/* Content */}
      <div className="relative z-10 flex h-full flex-col items-center justify-center text-center px-6">

        <h1
          className="text-6xl md:text-8xl font-extrabold tracking-tight text-white"
          style={{
            textShadow:
              "0 0 25px rgba(255,255,255,.45), 0 0 70px rgba(59,130,246,.35)",
          }}
        >
          Nova Intelligence
          <span className="block text-cyan-400">AI Platform</span>
        </h1>

        <p className="mt-6 max-w-2xl text-lg md:text-2xl text-slate-300">
          Enterprise Retail Intelligence Platform
        </p>

        <p className="mt-4 text-cyan-300 tracking-[0.3em] uppercase text-sm">
          Detect • Analyze • Predict
        </p>

        <button
          className="
            mt-10
            rounded-full
            border border-cyan-400/40
            bg-cyan-500/10
            px-8
            py-4
            text-white
            backdrop-blur-md
            transition
            hover:bg-cyan-500/20
            hover:scale-105
          "
        >
          Launch Platform
        </button>

      </div>
    </section>
  );
}