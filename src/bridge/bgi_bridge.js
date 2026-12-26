// BetterGI ClearScript V8 template polling genshin-kidou's local HTTP bridge.
// Place inside BetterGI's JS script folder; ensure kidou `bgi-bridge` is running on 127.0.0.1:18765.
const BRIDGE_URL = "http://127.0.0.1:18765";

(async function () {
    log.info("genshin-kidou BetterGI bridge polling started...");
    while (true) {
        try {
            const resp = await http.request({
                method: "GET",
                url: `${BRIDGE_URL}/poll`,
            });
            const data = JSON.parse(resp.body || "{}");
            if (data.task && data.task.path) {
                log.info(`Executing delegated route: ${data.task.path}`);
                let ok = true;
                let note = "done";
                try {
                    await pathingScript.runFile(data.task.path);
                } catch (runErr) {
                    ok = false;
                    note = String(runErr);
                    log.warn(`delegated route error: ${note}`);
                } finally {
                    await http.request({
                        method: "POST",
                        url: `${BRIDGE_URL}/complete`,
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ id: data.task.id, ok, note }),
                    });
                }
            }
        } catch (err) {
            log.warn(`bridge poll error: ${err}`);
        }
        await sleep(1500);
    }
})();
